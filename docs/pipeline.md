# Alur Kerja Pipeline PCI-ML

Dokumen ini menjelaskan cara kode di repositori ini bekerja, dari data
mentah sampai model terpilih dan interpretasi SHAP. Penjelasan ditulis per
tahap secara singkat.

## Ringkasan Alur

1. Persiapan data: memuat, membersihkan, dan merekayasa fitur.
2. Pembagian data latih dan data uji per ruas jalan.
3. Tuning hyperparameter untuk RF, XGBoost, dan ANN.
4. Repeated Stratified Group Cross-Validation untuk ketiga model.
5. Final fit pada seluruh data latih, lalu prediksi data uji.
6. Perbandingan model dan pemilihan model terbaik.
7. Interpretasi model terbaik dengan SHAP.

Pipeline dapat dijalankan melalui dua pintu masuk yang memakai fungsi tahap
yang sama persis: perintah CLI (`uv run pci-ml`) dan notebook
pci-ml.ipynb yang dijalankan sel berurutan dari atas ke bawah.

## Konfigurasi Utama

Nilai bawaan yang dipakai adalah: pencarian seed split sampai 100 seed,
proporsi data uji 20% dengan toleransi 1%, nilai PCI minimum 0, 5 fold
dengan 10 repeat, seed CV 42, tuning sebanyak 20 kandidat per model, dan
`threads` = 1. Setiap run selalu mencakup ketiga model (`rf`, `xgb`, `ann`).

Konfigurasi direpresentasikan oleh tag path:

- Tag split dirakit dari `n_seed`, `test_size`, `share_tol`, dan `pci_min`.
  Nilai bawaan menghasilkan `n100_t0.2_s0.01_p0`.
- Tag CV dirakit dari `folds`, `repeats`, `seed`, dan `tune_iter`. Nilai
  bawaan menghasilkan `f5_r10_s42_ti20`.
- Skenario fitur dipilih lewat `--feature-set` (`baseline` atau `engineered`)
  dan dipisahkan ke subfolder tersendiri agar artefak tidak saling menimpa.

Dengan konfigurasi bawaan, hasil berada di:

- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/baseline/` (55 fitur)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/engineered/` (59 fitur)

## 1. Persiapan Data

Tujuan tahap ini menyiapkan data segmen jalan yang bersih dan siap dipakai
model. Data sumber (.xlsx) dimuat, nama kolom kerusakan berkode nomor ASTM D6433
(jika ada) dinormalisasi ke nama baku, baris duplikat dibuang, baris tanpa
nilai PCI atau tanpa luas segmen dibuang, dan segmen dengan luas nol
dibuang.
Nilai PCI dibatasi pada rentang 0 sampai 100, sedangkan nilai kosong pada
fitur kerusakan diisi 0. Selanjutnya setiap kolom kerusakan diubah menjadi
density, yaitu kuantitas kerusakan dibagi luas segmen (SEGMENT_AREA),
dibatasi pada rentang 0 sampai 1.

Dari density tersebut disiapkan dua skenario fitur (tanpa DV/TDV/CDV):

- **Skenario 1 (Baseline, 55 fitur):** hanya `RAW_FEATURES` densitas
  (18 jenis × L/M/H + `POLISH_AGG`), sesuai ASTM D6433 Pasal 9.1-9.2.
- **Skenario 2 (Rekayasa Fitur Berbasis ASTM, 59 fitur):** 55 fitur dasar
  ditambah `TOTAL_DENSITY`, `TOTAL_L`, `TOTAL_M`, `TOTAL_H` (agregasi densitas,
  Pasal 9.5.5.1).

Split disimpan sebagai superset kanonik (55 raw + 4 fitur rekayasa); pemilihan
skenario dilakukan saat tuning/CV/final fit dengan mem-filter kolom fitur.

Pada dataset saat ini tersedia 1.177 segmen setelah pembersihan.

## 2. Pembagian Data Latih dan Data Uji

Tujuan tahap ini membagi data menjadi data latih (80%) dan data uji (20%)
berdasarkan ruas jalan (ROAD_ID), bukan per baris, agar model diuji pada
jalan yang benar-benar belum pernah dilihat. Pembagian dipilih dari seed
GroupShuffleSplit pertama yang memenuhi tiga kriteria: proporsi data uji
sesuai target dengan toleransi 1%, tidak ada fitur yang hanya muncul di
data uji, dan data uji memuat sekurang-kurangnya satu ruas dengan PCI = 0.

Hasilnya disimpan pada folder
`outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/` sebagai `train.csv`, `test.csv`,
dan `meta.json`. Pada konfigurasi saat ini seed yang terpilih adalah 39, dengan
939 baris latih dari 27 ruas dan 238 baris uji dari 7 ruas.

Tahap ini menghasilkan figur: `01_distribusi_jenis_kerusakan.png`.
Bila split dibuat ulang, artefak CV kedua skenario di bawah tag CV yang sama
dibersihkan agar tidak stale.

## 3. Tuning Hyperparameter

Tujuan tahap ini mencari kombinasi hyperparameter terbaik untuk
masing-masing model: Random Forest (RF), XGBoost, dan Artificial Neural
Network (ANN). Sebanyak 20 kandidat diambil secara acak dari ruang pencarian
tiap model memakai ParameterSampler dengan seed tetap. Setiap kandidat
dievaluasi memakai fold pertama dari protokol Repeated Stratified Group
Cross-Validation, dan kandidat terbaik adalah yang memberikan rata-rata MAE
per fold terendah.

Hasil tahap ini adalah berkas
`rf/tuned_params.json`,
`xgb/tuned_params.json`,
dan `ann/tuned_params.json`.
Berkas ini berisi parameter terbaik dan skor tuning terbaiknya. Metrik hasil
ketiga model dicantumkan pada [Berkas Hasil Pipeline](results.md).

## 4. Repeated Stratified Group Cross-Validation

Data latih dibagi berdasarkan ruas jalan (ROAD_ID) ke dalam 5 fold, lalu
pembagian diulang sebanyak 10 repeat dengan susunan berbeda setiap kali.
Pada setiap fold, model dilatih menggunakan ruas jalan lain dan diuji pada
ruas yang ditahan, sehingga diperoleh prediksi out-of-fold untuk seluruh
data latih pada setiap repeat. Nilai prediksi dari seluruh model dibatasi
pada rentang fisik PCI 0 sampai 100. Pembagian fold dijaga seimbang dari segi
ukuran dan sebaran bin PCI (0-20, 20-40, 40-60, 60-80, 80-100, dan 100).

Hasil tahap ini adalah ringkasan hasil repeated stratified group CV dan grafik performa setiap model di masing-masing folder model:

`outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/<feature_set>/<model>`

## 5. Final Fit dan Prediksi Data Uji

Tujuan tahap ini melatih ulang tiap model dengan parameter terbaiknya pada
seluruh data latih, kemudian memprediksi data uji. Berkas model disimpan
pada masing-masing folder model. Prediksi data uji disimpan sebagai
`test_predictions.csv` pada masing-masing folder tersebut, berisi kolom
ruas jalan, nilai aktual, nilai prediksi, dan residual, beserta skor uji
MAE, RMSE, dan R² pada `summary.json` di folder yang sama.

## 6. Perbandingan Model dan Pemilihan Model Terbaik

Tujuan tahap ini memilih satu model terbaik secara adil dari hasil Repeated
Cross-Validation bagian 4. Peringkat utama memakai rata-rata MAE per repeat
terendah. Apabila beberapa model berada dalam selisih satu standard error
dari yang terbaik, pemenangnya dipilih berdasarkan RMSE rata-rata
terendah, lalu jumlah repeat terbanyak yang dimenangkan (repeat dengan MAE
terendah). Data uji tidak dipakai untuk memilih model; data uji hanya
dipakai sebagai evaluasi akhir pada bagian 5.

Hasil tahap ini adalah
`outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/<feature_set>/summary.json`, berisi
model terpilih, nilai standard error dan batas 1-SE, urutan peringkat
lengkap, dan skor uji tiap model. Angka lengkap peringkat tercantum pada [Berkas Hasil Pipeline](results.md).

## 7. Interpretasi Model Terbaik dengan SHAP

Tujuan tahap ini menjelaskan faktor apa saja yang paling memengaruhi
prediksi model terpilih pada data uji. Nilai SHAP dihitung untuk setiap
fitur dan setiap segmen uji, dengan baseline berupa segmen tanpa kerusakan
(semua fitur model bernilai nol). Nilai SHAP dihitung dari output mentah model
sebelum pembatasan rentang 0 sampai 100 agar sifat aditif dan kontribusi fitur
tetap terjaga. Nilai SHAP kemudian diagregasikan per jenis kerusakan
(19 jenis) dan dilaporkan terpisah untuk fitur agregat hasil rekayasa
(4 fitur pada Skenario 2; kosong pada Skenario 1), karena fitur agregat
merupakan turunan/penjumlahan fitur mentah.

Hasil tahap ini tersimpan di:

`outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/<feature_set>/shap/`



## Katalog Artefak
**Legenda Path:**
* `$BASE` = `outputs/pci-ml-26/n100_t0.2_s0.01_p0`
* `$CV` = `$BASE/f5_r10_s42_ti20`
* `$SCENARIO` = `$CV/<feature_set>` (`baseline` atau `engineered`)
* `{model}` = `rf`, `xgb`, `ann`

<div align="center">

| Path | Keterangan |
|---|---|
| `$BASE/split/train.csv` | Data latih (superset kanonik). |
| `$BASE/split/test.csv` | Data uji (superset kanonik). |
| `$BASE/split/meta.json` | Seed, parameter split, dan daftar fitur superset. |
| `$BASE/split/01_distribusi_jenis_kerusakan.png` | Distribusi jenis kerusakan latih versus uji. |
| `$SCENARIO/config.json` | Metadata argumen run, skenario fitur, tag split/CV, dan daftar fitur model. |
| `$SCENARIO/folds.csv` | Tabel audit pembagian fold untuk semua repeat. |
| `$SCENARIO/summary.json` | Model terpilih, standard error, batas 1-SE, peringkat, dan skor uji tiap model. |
| `$SCENARIO/{model}/tuned_params.json` | Parameter terbaik dan skor tuning untuk RF, XGBoost, dan ANN. |
| `$SCENARIO/{model}/repeats.csv` | Metrik per repeat untuk RF, XGBoost, dan ANN. |
| `$SCENARIO/{model}/summary.json` | Ringkasan lengkap tiap model, termasuk fitur skenario dan skor uji. |
| `$SCENARIO/{model}/test_predictions.csv` | Prediksi data uji untuk masing-masing model. |
| `$SCENARIO/rf/rf.joblib` | Model final RF. |
| `$SCENARIO/xgb/xgb.ubj` | Model final XGBoost. |
| `$SCENARIO/ann/ann.pt` | Model final ANN. |
| `$SCENARIO/{model}/oof/repeat_01.csv` s.d. `repeat_10.csv` | Prediksi out-of-fold tiap model per repeat. |
| `$SCENARIO/rf/03a_mae_per_repeat_rf.png` | Grafik MAE per repeat RF. |
| `$SCENARIO/rf/03b_prediksi_oof_rf.png` | Grafik prediksi OOF RF. |
| `$SCENARIO/xgb/04a_mae_per_repeat_xgb.png` | Grafik MAE per repeat XGBoost. |
| `$SCENARIO/xgb/04b_prediksi_oof_xgb.png` | Grafik prediksi OOF XGBoost. |
| `$SCENARIO/ann/05a_mae_per_repeat_ann.png` | Grafik MAE per repeat ANN. |
| `$SCENARIO/ann/05b_prediksi_oof_ann.png` | Grafik prediksi OOF ANN. |
| `$SCENARIO/shap/shap_values.csv` | Nilai SHAP per fitur dan segmen uji. |
| `$SCENARIO/shap/shap_distress_type_ranking.csv` | Peringkat kontribusi per jenis kerusakan (19 jenis). |
| `$SCENARIO/shap/shap_engineered_ranking.csv` | Peringkat kontribusi fitur agregat (kosong pada baseline). |
| `$SCENARIO/shap/shap_meta.json` | Metadata explainer, baseline, fitur model, dan path artefak SHAP. |
| `$SCENARIO/shap/06_shap_distress_type_importance_<model>.png` | Grafik kontribusi jenis kerusakan model pemenang. |

</div>

File `.pipeline.lock` pada folder skenario (`$SCENARIO/`) bukan artefak: berkas
ini hanya menandakan pipeline sedang berjalan dan dihapus di blok `finally`.

## Perilaku dan Reproduksibilitas

CLI memeriksa keberadaan seluruh artefak per stage. Status `complete`
membuatnya berhenti tanpa training; status `partial` menjalankan hanya stage
yang belum lengkap lewat `ensure_stage`, lengkap dengan pembuangan artefak
hilir yang basi; status `absent` menjalankan keenam stage. `--force` menghapus
folder skenario target (`$SCENARIO/`) lalu menjalankan semua stage. Regenerasi
split membersihkan seluruh folder CV di bawah tag CV yang sama (`$CV/`) karena
split dipakai bersama oleh kedua skenario. Karena pengecekan tidak memakai hash,
perubahan pada isi dataset dengan nama berkas sama tidak terdeteksi otomatis -
`--force` adalah jalan keluarnya. Lock `O_CREAT|O_EXCL` mencegah dua proses
menulis artefak skenario yang sama bersamaan. Notebook memakai `is_stage_complete`
dan `stage_run` yang sama serta tidak menulis lock maupun `config.json` selama
semua stage lengkap.

Hasil dapat direproduksi karena semua sumber acakan memakai seed tetap:
seed pencarian split, seed pembuatan fold per repeat, seed penarikan
kandidat tuning, dan seed pelatihan tiap fold yang diturunkan dari seed CV,
nomor repeat, dan nomor fold. Khusus ANN, jumlah thread PyTorch dipatok
satu di dalam fungsi tahap agar hasil dari CLI dan notebook identik.
Opsi `--threads` pada CLI mengatur paralelisme RF dan XGBoost pada tahap CV dan final fit (tahap tuning memakai `n_jobs=-1`).

## Istilah

- PCI (Pavement Condition Index): nilai kondisi perkerasan 0 sampai 100;
  100 berarti tanpa kerusakan, 0 berarti kerusakan terburuk.
- ROAD_ID: pengenal ruas jalan; pembagian latih/uji dan fold selalu utuh
  per ruas agar tidak ada ruas yang sama di kedua sisi.
- Density: kuantitas suatu kerusakan dibagi luas segmen (SEGMENT_AREA).
- Fold: satu kelompok pengujian dalam cross-validation.
- Repeat: satu kali pengulangan lengkap kelima fold.
- Out-of-fold (OOF): prediksi untuk baris yang tidak ikut melatih model
  pada fold tersebut.
- MAE, RMSE, R²: ukuran besarnya galat prediksi; MAE dan RMSE makin kecil
  makin baik, R² makin dekat ke 1 makin baik.
- Hyperparameter: pengaturan model yang dipilih lewat tuning, misalnya
  kedalaman maksimum pohon pada RF atau laju pembelajaran pada XGBoost.
- SHAP: metode untuk mengukur kontribusi tiap fitur terhadap satu prediksi.
- Artefak: berkas hasil yang tersimpan antar-tahap (CSV, JSON, gambar,
  dan berkas model).
