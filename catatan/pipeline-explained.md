# Penjelasan Pipeline PCI-ML dari Awal sampai Akhir

Dokumen ini menjelaskan cara kode di repositori ini bekerja, dari data mentah
sampai model terpilih dan interpretasi SHAP. Penjelasan ditulis per tahap,
pendek, dan tidak bergantung pada sistem operasi: semua path ditulis relatif
terhadap folder proyek dengan garis miring (/), dan semua perintah memakai
uv run.

## Ringkasan Alur

1. Persiapan data — memuat, membersihkan, dan merekayasa fitur.
2. Pembagian data latih dan data uji per ruas jalan.
3. Tuning hyperparameter untuk RF, XGBoost, dan ANN.
4. Repeated Stratified Group Cross-Validation untuk ketiga model.
5. Final fit pada seluruh data latih, lalu prediksi data uji.
6. Perbandingan model dan pemilihan model terbaik.
7. Interpretasi model terbaik dengan SHAP.

Pipeline dapat dijalankan melalui dua pintu masuk yang memakai fungsi tahap
yang sama persis: perintah CLI, atau notebook pci-ml-26.ipynb yang dijalankan
sel berurutan dari atas ke bawah.

## Prasyarat dan Cara Menjalankan

- Python 3.12 (versi persis tercantum di berkas .python-version).
- Dependensi terpasang dengan uv sync.
- Dataset sumber berformat .xlsx.

Perintah utama:

    uv run python -m pci_ml.repeated_cv --stage all

Tahap dapat juga dijalankan sendiri-sendiri memakai --stage split,
--stage models, atau --stage shap, dan model tertentu dapat dipilih dengan
--models rf (atau xgb, ann). Setelah uv sync, perintah dengan nama pci-ml
juga tersedia dan setara.

## Konfigurasi Utama

Nilai bawaan yang dipakai selama ini adalah: pencarian seed split sampai
100 seed, proporsi data uji 20% dengan toleransi 1%, nilai PCI minimum 0,
5 fold dengan 10 repeat, seed CV 42, dan tuning sebanyak 20 kandidat per
model. Konfigurasi notebook dan CLI selalu sama.

Tag folder hasil dibentuk dari DEFAULT_SPLIT_PARAMS pada berkas
src/pci_ml/repeated_cv.py (nilai yang sama tercantum sebagai
SPLIT_PARAMS di notebook): n_seed=100, test_size=0.2, share_tol=0.01,
dan pci_min=0. Rumusnya adalah
n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}, sehingga nilai bawaan
menghasilkan tag n100_t0.2_s0.01_p0. Semua path konkret di dokumen ini,
dan seluruh artefak yang ter-commit, memakai tag tersebut bersama nama
dataset pci-ml-26. Apabila parameter split diubah, tag berubah dan
hasil akan tersimpan pada folder bertag baru.

## Tahap 1 — Persiapan Data

Tujuan tahap ini menyiapkan data segmen jalan yang bersih dan siap dipakai
model. Data sumber (.xlsx) dimuat, baris duplikat dibuang, baris tanpa nilai
PCI atau tanpa luas segmen dibuang, dan segmen dengan luas nol dibuang.
Nilai PCI dibatasi pada rentang 0 sampai 100, sedangkan nilai kosong pada
fitur kerusakan diisi 0. Selanjutnya setiap kolom kerusakan diubah menjadi
density, yaitu luas kerusakan dibagi luas segmen (SEGMENT_AREA), dibatasi
pada rentang 0 sampai 1. Terakhir dibuat empat fitur agregat: TOTAL_DENSITY
serta total per tingkat keparahan rendah, sedang, dan tinggi (TOTAL_L,
TOTAL_M, TOTAL_H).

Hasil tahap ini adalah satu tabel data berisi 61 fitur dengan PCI sebagai
target. Pada dataset saat ini tersedia 1.177 segmen setelah pembersihan.

## Tahap 2 — Pembagian Data Latih dan Data Uji

Tujuan tahap ini membagi data menjadi data latih (80%) dan data uji (20%)
berdasarkan ruas jalan (ROAD_ID), bukan per baris, agar model diuji pada
jalan yang benar-benar belum pernah dilihat. Pembagian dipilih dari seed
GroupShuffleSplit pertama yang memenuhi tiga kriteria: proporsi data uji
sesuai target dengan toleransi 1%, tidak ada fitur yang hanya muncul di
data uji, dan data uji memuat sekurang-kurangnya satu ruas dengan PCI = 0.

Hasilnya disimpan sebagai berkas train.csv, test.csv, dan meta.json pada
folder datasets/pci-ml-26/n100_t0.2_s0.01_p0/. Tag split dibentuk otomatis dari DEFAULT_SPLIT_PARAMS
(n_seed, test_size, share_tol, pci_min) dengan format
n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}, yang dengan nilai
bawaan saat ini menghasilkan tag n100_t0.2_s0.01_p0. Pada konfigurasi saat ini
seed yang terpilih adalah 39, dengan 939 baris latih dari 27 ruas dan
238 baris uji dari 7 ruas. Apabila berkas-berkas ini sudah ada, tahap ini
memuatnya kembali tanpa mengubah pembagian.

## Tahap 3 — Tuning Hyperparameter

Tujuan tahap ini mencari kombinasi hyperparameter terbaik untuk
masing-masing model: Random Forest (RF), XGBoost, dan Artificial Neural
Network (ANN). Sebanyak 20 kandidat combination diambil secara acak dari
ruang pencarian tiap model memakai ParameterSampler dengan seed tetap.
Setiap kandidat dievaluasi memakai fold pertama dari protokol Repeated
Stratified Group Cross-Validation, dan kandidat terbaik adalah yang
memberikan rata-rata MAE per fold terendah.

Hasil tahap ini adalah berkas tuned_params.json per model, berisi parameter
terbaik dan skor tuning terbaiknya. Parameter terpilih pada dataset saat
ini tercantum pada Lampiran.

## Tahap 4 — Repeated Stratified Group Cross-Validation

Data latih dibagi berdasarkan ruas jalan (ROAD_ID) ke dalam 5 fold, lalu
pembagian diulang sebanyak 10 repeat dengan susunan berbeda setiap kali.
Pada setiap fold, model dilatih menggunakan ruas jalan lain dan diuji pada
ruas yang ditahan, sehingga diperoleh prediksi out-of-fold untuk seluruh
data latih pada setiap repeat. Pembagian fold dijaga seimbang dari segi
ukuran dan sebaran bin PCI (0-20, 20-40, 40-60, 60-80, 80-100, dan 100).
Hasil tahap ini adalah ringkasan galat per repeat, agregat mean dan standar
deviasi MAE/RMSE/R², rincian galat per bin PCI dan per ruas jalan, berkas
prediksi out-of-fold per repeat, dan grafik performa tiap model. Data uji
tidak digunakan pada tahap ini.

## Tahap 5 — Final Fit dan Prediksi Data Uji

Tujuan tahap ini melatih ulang tiap model dengan parameter terbaiknya
pada seluruh data latih, kemudian memprediksi data uji. Berkas model disimpan pada folder models/pci-ml-26_n100_t0.2_s0.01_p0/
dengan ekstensi asli tiap algoritma (.joblib untuk RF, .ubj untuk XGBoost,
.pt untuk ANN). Prediksi data uji disimpan sebagai berkas CSV per model
pada folder outputs/pci-ml-26_n100_t0.2_s0.01_p0/predictions/, berisi kolom
ruas jalan, nilai aktual, nilai prediksi, dan residual, beserta skor uji
MAE, RMSE, dan R² pada summary.json milik masing-masing model.

## Tahap 6 — Perbandingan Model dan Pemilihan Model Terbaik

Tujuan tahap ini memilih satu model terbaik secara adil dari hasil
Repeated Cross-Validation Tahap 4. Peringkat utama memakai rata-rata MAE
per repeat terendah. Apabila beberapa model berada dalam selisih satu
standard error dari yang terbaik, pemenangnya dipilih berdasarkan RMSE
rata-rata terendah, lalu jumlah repeat terbanyak yang dimenangkan
(repeat dengan MAE terendah). Data uji tidak dipakai untuk memilih model;
data uji hanya dipakai sebagai evaluasi akhir pada Tahap 5.

Hasil tahap ini adalah berkas summary.json tingkat atas pada folder
repeated_cv, berisi model terpilih, nilai standard error dan batas
1-SE, urutan peringkat lengkap, dan skor uji tiap model. Pada dataset
saat ini model terpilih adalah XGBoost.

## Tahap 7 — Interpretasi Model Terbaik dengan SHAP

Tujuan tahap ini menjelaskan faktor apa saja yang paling memengaruhi
prediksi model terpilih pada data uji. Nilai SHAP dihitung untuk setiap
fitur dan setiap segmen uji, dengan baseline berupa segmen tanpa kerusakan
semua bernilai nol. Nilai SHAP kemudian diagregasikan per jenis kerusakan
(19 jenis) dan dilaporkan terpisah untuk empat fitur agregat hasil
rekayasa, karena fitur agregat merupakan penjumlahan fitur mentah.

Hasil tahap ini adalah berkas nilai SHAP per segmen, tabel peringkat
kontribusi per jenis kerusakan, tabel peringkat fitur agregat, metadata
JSON, dan grafik batang kontribusi jenis kerusakan, semuanya disimpan
pada folder outputs/pci-ml-26_n100_t0.2_s0.01_p0/shap/ dan figures/
dengan kata kunci shap pada nama berkasnya. Untuk RF dan XGBoost dipakai
TreeExplainer; apabila ANN yang terpilih, dipakai DeepExplainer.

## Pemetaan Notebook

Notebook menjalankan tahap yang sama dalam urutan tetap. Bagian persiapan
data menampilkan pratinjau tabel hasil Tahap 1. Bagian pembagian data
menjalankan Tahap 2 secara cerdas: berkas split yang ada dimuat kembali,
dan hanya dibuat bila belum ada. Bagian berikutnya memuat grafik distribusi
jenis kerusakan (latih versus uji), lalu satu bagian per model untuk
Tahap 3 sampai 5, diikuti bagian perbandingan model (Tahap 6) dan bagian
SHAP (Tahap 7). Setiap sel yang berhubungan dengan artefak selalu memeriksa
terlebih dahulu apakah berkas hasilnya sudah ada; bila ada, berkas itu yang
dimuat dan ditampilkan, dan bila belum ada, fungsi tahap dijalankan,
hasilnya disimpan, lalu ditampilkan.

## Katalog Artefak

- datasets/pci-ml-26/n100_t0.2_s0.01_p0/train.csv dan test.csv — data latih dan uji
  hasil Tahap 2, beserta meta.json berisi seed, parameter, dan daftar fitur.
- models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/folds.csv — tabel audit pembagian
  fold untuk semua repeat.
- models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/(rf, xgb, atau ann)/tuned_params.json — hasil
  Tahap 3; oof_repeat_01.csv s.d. oof_repeat_10.csv — prediksi out-of-fold per repeat;
  repeats.csv — metrik per repeat; summary.json — ringkasan lengkap model.
- models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/summary.json — hasil Tahap 6.
- models/pci-ml-26_n100_t0.2_s0.01_p0/pci-ml-26_rf.joblib, pci-ml-26_xgb.ubj, dan pci-ml-26_ann.pt — berkas model final Tahap 5.
- outputs/pci-ml-26_n100_t0.2_s0.01_p0/predictions/ — prediksi data uji per model.
- outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/ — grafik distribusi kerusakan,
  performa repeated CV per model, dan grafik SHAP.
- outputs/pci-ml-26_n100_t0.2_s0.01_p0/shap/ — seluruh keluaran numerik Tahap 7.

## Perilaku dan Reproduksibilitas

Pipeline bersikap fail-fast: kesalahan dibiarkan terjadi secara terbuka
tanpa mekanisme pemulihan di tengah jalan dan tanpa format artefak lama
yang masih didukung. Karena satu rangkaian penuh hanya memerlukan waktu
kurang lebih 17 menit pada mesin yang terverifikasi, kegagalan cukup
ditangani dengan menjalankan ulang pipeline dari awal.

Hasil dapat direproduksi karena semua sumber acakan memakai seed tetap:
seed pencarian split, seed pembuatan fold per repeat, seed penarikan
kandidat tuning, dan seed pelatihan tiap fold yang diturunkan dari seed CV,
nomor repeat, dan nomor fold. Khusus ANN, jumlah thread PyTorch dipatok
satu di dalam fungsi tahap agar hasil dari CLI dan notebook identik.
Parameter --threads pada CLI hanya mengatur paralelisme RF dan XGBoost.

## Istilah

- PCI (Pavement Condition Index): nilai kondisi perkerasan 0 sampai 100;
  100 berarti tanpa kerusakan, 0 berarti kerusakan terburuk.
- ROAD_ID: pengenal ruas jalan; pembagian latih/uji dan fold selalu utuh
  per ruas agar tidak ada ruas yang sama di kedua sisi.
- Density: luas suatu kerusakan dibagi luas segmen (SEGMENT_AREA).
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

## Lampiran — Hasil dengan Konfigurasi Saat Ini

Parameter terpilih hasil Tahap 3:

- RF: n_estimators 300, max_depth 20, min_samples_split 2,
  min_samples_leaf 1, max_features 0.4, max_samples 0.7.
- XGBoost: n_estimators 300, max_depth 5, learning_rate 0.1,
  subsample 0.6, colsample_bytree 0.7, min_child_weight 3, gamma 0.3,
  reg_lambda 3.
- ANN: hidden_layers (128, 64), activation relu, dropout 0.0,
  learning_rate 0.003, weight_decay 0.0, batch_size 64.

Hasil Tahap 4 sampai 7 pada dataset saat ini (seed split 39, winner XGBoost
dengan 9 dari 10 repeat dimenangkan):

- XGBoost: CV MAE 4.40 ± 0.18, RMSE CV 7.34, R² CV 0.907;
  MAE uji 2.91, RMSE uji 4.91, R² uji 0.960.
- ANN: CV MAE 5.08 ± 0.41, RMSE CV 8.63, R² CV 0.871;
  MAE uji 3.10, RMSE uji 5.00, R² uji 0.959.
- RF: CV MAE 5.94 ± 0.12, RMSE CV 9.12, R² CV 0.856;
  MAE uji 3.95, RMSE uji 6.21, R² uji 0.937.
