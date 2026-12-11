# Alur Kerja Pipeline PCI-ML

Dokumen ini menjelaskan cara kode di repositori ini bekerja, dari data
mentah sampai model terpilih dan interpretasi SHAP. Penjelasan ditulis per
tahap secara singkat. Seluruh path ditulis relatif terhadap folder proyek
dengan garis miring (/), dan seluruh perintah memakai uv run.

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
pci-ml-26.ipynb yang dijalankan sel berurutan dari atas ke bawah. CLI adalah
pintu utama: ia memanggil `check_artifacts` untuk membandingkan
`manifest.json` dengan fingerprint konfigurasi, lalu menjalankan hanya stage
yang belum lengkap. Notebook adalah pintu sampingan untuk lampiran cetak: ia
memanggil langsung fungsi-fungsi stage yang sama, tetapi mengarahkan
`RUN_ROOT` ke `notebook_output/` sehingga tidak berbagi artefak maupun
manifest dengan CLI. Perintah pemasangan dependensi dan perintah cepat
tercantum di README.md.

## Konfigurasi Utama

Nilai bawaan yang dipakai adalah: pencarian seed split sampai 100 seed,
proporsi data uji 20% dengan toleransi 1%, nilai PCI minimum 0, 5 fold
dengan 10 repeat, seed CV 42, dan tuning sebanyak 20 kandidat per model.
Konfigurasi notebook dan CLI selalu sama.

Tag folder hasil dibentuk dari DEFAULT_SPLIT_PARAMS pada berkas
src/pci_ml/repeated_cv.py (nilai yang sama tercantum sebagai SPLIT_PARAMS
di notebook): n_seed=100, test_size=0.2, share_tol=0.01, dan pci_min=0.
Rumusnya adalah n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}, sehingga
nilai bawaan menghasilkan tag n100_t0.2_s0.01_p0. Seluruh path konkret di
dokumen ini, dan seluruh artefak hasil eksperimen, memakai tag tersebut
bersama nama dataset pci-ml-26. Apabila parameter split diubah, tag berubah
dan hasil akan tersimpan pada folder bertag baru.

Tag tidak memuat `folds`, `repeats`, `seed`, `tune_iter`, `models`, atau
isi dataset. Kelemahan itu ditutup oleh `config_hash` di `manifest.json`,
yang dihitung dari seluruh argumen tersebut plus `dataset_sha256` dan
`PIPELINE_VERSION`. Perubahan pada salah satunya memicu status `mismatch`
dan seluruh stage dijalankan ulang.

## 1. Persiapan Data

Tujuan tahap ini menyiapkan data segmen jalan yang bersih dan siap dipakai
model. Data sumber (.xlsx) dimuat, baris duplikat dibuang, baris tanpa nilai
PCI atau tanpa luas segmen dibuang, dan segmen dengan luas nol dibuang.
Nilai PCI dibatasi pada rentang 0 sampai 100, sedangkan nilai kosong pada
fitur kerusakan diisi 0. Selanjutnya setiap kolom kerusakan diubah menjadi
density, yaitu kuantitas kerusakan dibagi luas segmen (SEGMENT_AREA),
dibatasi pada rentang 0 sampai 1. Terakhir dibuat empat fitur agregat:
TOTAL_DENSITY serta total per tingkat keparahan rendah, sedang, dan tinggi
(TOTAL_L, TOTAL_M, TOTAL_H).

Hasil tahap ini adalah satu tabel data berisi 59 fitur (55 kolom
kerusakan mentah dan 4 fitur agregat) dengan PCI sebagai target. Pada
dataset saat ini tersedia 1.177 segmen setelah pembersihan.

## 2. Pembagian Data Latih dan Data Uji

Tujuan tahap ini membagi data menjadi data latih (80%) dan data uji (20%)
berdasarkan ruas jalan (ROAD_ID), bukan per baris, agar model diuji pada
jalan yang benar-benar belum pernah dilihat. Pembagian dipilih dari seed
GroupShuffleSplit pertama yang memenuhi tiga kriteria: proporsi data uji
sesuai target dengan toleransi 1%, tidak ada fitur yang hanya muncul di
data uji, dan data uji memuat sekurang-kurangnya satu ruas dengan PCI = 0.

Hasilnya disimpan sebagai berkas train.csv, test.csv, dan meta.json pada
folder datasets/pci-ml-26/n100_t0.2_s0.01_p0/. Tag split dibentuk otomatis
dari DEFAULT_SPLIT_PARAMS (n_seed, test_size, share_tol, pci_min) dengan
format n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}, yang dengan nilai
bawaan saat ini menghasilkan tag n100_t0.2_s0.01_p0. Pada konfigurasi saat
ini seed yang terpilih adalah 39, dengan 939 baris latih dari 27 ruas dan
238 baris uji dari 7 ruas. Tahap ini juga menghasilkan figur
`outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/01_distribusi_jenis_kerusakan.png`
(distribusi jenis kerusakan pada data latih versus uji) dan menulis
`manifest.json`. Tahap ini membuat ulang split bila statusnya `pending`;
bila sudah lengkap, notebook hanya memuat hasilnya.

## 3. Tuning Hyperparameter

Tujuan tahap ini mencari kombinasi hyperparameter terbaik untuk
masing-masing model: Random Forest (RF), XGBoost, dan Artificial Neural
Network (ANN). Sebanyak 20 kandidat diambil secara acak dari ruang pencarian
tiap model memakai ParameterSampler dengan seed tetap. Setiap kandidat
dievaluasi memakai fold pertama dari protokol Repeated Stratified Group
Cross-Validation, dan kandidat terbaik adalah yang memberikan rata-rata MAE
per fold terendah.

Hasil tahap ini adalah berkas tuned_params.json per model, berisi parameter
terbaik dan skor tuning terbaiknya. Parameter terpilih beserta metrik
hasilnya dicantumkan pada Berkas Hasil Pipeline (results.md).

## 4. Repeated Stratified Group Cross-Validation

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

## 5. Final Fit dan Prediksi Data Uji

Tujuan tahap ini melatih ulang tiap model dengan parameter terbaiknya pada
seluruh data latih, kemudian memprediksi data uji. Berkas model disimpan
pada folder models/pci-ml-26_n100_t0.2_s0.01_p0/ dengan ekstensi asli tiap
algoritma (.joblib untuk RF, .ubj untuk XGBoost, .pt untuk ANN). Prediksi
data uji disimpan sebagai berkas CSV per model pada folder
outputs/pci-ml-26_n100_t0.2_s0.01_p0/predictions/, berisi kolom ruas jalan,
nilai aktual, nilai prediksi, dan residual, beserta skor uji MAE, RMSE,
dan R² pada summary.json milik masing-masing model.

## 6. Perbandingan Model dan Pemilihan Model Terbaik

Tujuan tahap ini memilih satu model terbaik secara adil dari hasil Repeated
Cross-Validation bagian 4. Peringkat utama memakai rata-rata MAE per repeat
terendah. Apabila beberapa model berada dalam selisih satu standard error
dari yang terbaik, pemenangnya dipilih berdasarkan RMSE rata-rata
terendah, lalu jumlah repeat terbanyak yang dimenangkan (repeat dengan MAE
terendah). Data uji tidak dipakai untuk memilih model; data uji hanya
dipakai sebagai evaluasi akhir pada bagian 5.

Hasil tahap ini adalah berkas summary.json tingkat atas pada folder
repeated_cv, berisi model terpilih, nilai standard error dan batas 1-SE,
urutan peringkat lengkap, dan skor uji tiap model. Pada dataset saat ini
model terpilih adalah XGBoost. Angka lengkap peringkat tercantum pada
Berkas Hasil Pipeline (results.md).

## 7. Interpretasi Model Terbaik dengan SHAP

Tujuan tahap ini menjelaskan faktor apa saja yang paling memengaruhi
prediksi model terpilih pada data uji. Nilai SHAP dihitung untuk setiap
fitur dan setiap segmen uji, dengan baseline berupa segmen tanpa kerusakan
semua bernilai nol. Nilai SHAP kemudian diagregasikan per jenis kerusakan
(19 jenis) dan dilaporkan terpisah untuk empat fitur agregat hasil
rekayasa, karena fitur agregat merupakan penjumlahan fitur mentah.

Hasil tahap ini adalah berkas nilai SHAP per segmen, tabel peringkat
kontribusi per jenis kerusakan, tabel peringkat fitur agregat, metadata
JSON, dan grafik batang kontribusi jenis kerusakan
`outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/06_shap_distress_type_importance_<winner>.png`.
Figur 06 kini digambar oleh `save_shap_outputs` sehingga dihasilkan baik
oleh CLI maupun notebook; sebelumnya hanya notebook yang membuatnya.
Bila pemenang berubah, artefak SHAP milik pemenang lama dihapus. Untuk RF
dan XGBoost dipakai TreeExplainer;
apabila ANN yang terpilih, dipakai DeepExplainer. Temuan SHAP pada dataset
saat ini diuraikan pada Berkas Hasil Pipeline (results.md).

## Pemetaan Notebook

Notebook tetap berisi 21 sel (12 markdown dan 9 code) dengan ID yang sama.
Sel konfigurasi menetapkan `PCI_ML_RUN_ROOT` ke `notebook_output/` sebelum
mengimpor `pci_ml`, membuat `PipelineConfig`, lalu mencetak root dan tag.
Sel pratinjau data hanya menampilkan hasil `prepare_data`. Sel pembagian,
tiga sel model, sel perbandingan, dan sel SHAP memanggil langsung
`ensure_split`, `run_model_stage`, `compare_stage`, dan `shap_stage` dengan
stage berturut-turut `split`, `rf`, `xgb`, `ann`, `compare`, dan `shap` —
fungsi yang sama persis dengan yang dipakai CLI. Notebook tidak menulis
`manifest.json` maupun `.pipeline.lock`, sehingga tidak pernah
mengubah status artefak CLI. Dataset mentah tetap dibaca dari `datasets/`,
sedangkan seluruh hasil masuk ke `notebook_output/datasets/`,
`notebook_output/models/`, dan `notebook_output/outputs/`. Karena itu,
Run All dari kondisi kosong menghasilkan artefak yang secara numerik identik
dengan CLI end-to-end, namun terisolasi. Figur 01 ditampilkan dari path
helper `distribution_figure_path`, sedangkan figur 06 digambar di dalam
stage SHAP.

## Katalog Artefak

<div align="center">

| Path | Keterangan |
|---|---|
| `datasets/pci-ml-26/n100_t0.2_s0.01_p0/train.csv` | Data latih hasil bagian 2. |
| `datasets/pci-ml-26/n100_t0.2_s0.01_p0/test.csv` | Data uji hasil bagian 2. |
| `datasets/pci-ml-26/n100_t0.2_s0.01_p0/meta.json` | Seed, parameter split, dan daftar fitur hasil bagian 2. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/folds.csv` | Tabel audit pembagian fold untuk semua repeat. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/(rf, xgb, atau ann)/tuned_params.json` | Hasil bagian 3: parameter terbaik dan skor tuning tiap model. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/(rf, xgb, atau ann)/oof_repeat_01.csv s.d. oof_repeat_10.csv` | Prediksi out-of-fold per repeat. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/(rf, xgb, atau ann)/repeats.csv` | Metrik per repeat. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/(rf, xgb, atau ann)/summary.json` | Ringkasan lengkap tiap model. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/summary.json` | Hasil bagian 6: model terpilih, standard error, batas 1-SE, peringkat, dan skor uji tiap model. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/pci-ml-26_rf.joblib` | Model final RF hasil bagian 5. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/pci-ml-26_xgb.ubj` | Model final XGBoost hasil bagian 5. |
| `models/pci-ml-26_n100_t0.2_s0.01_p0/pci-ml-26_ann.pt` | Model final ANN hasil bagian 5. |
| `outputs/pci-ml-26_n100_t0.2_s0.01_p0/manifest.json` | Fingerprint konfigurasi dan hash SHA-256 seluruh artefak per stage. |
| `outputs/pci-ml-26_n100_t0.2_s0.01_p0/predictions/` | Prediksi data uji per model. |
| `outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/01_distribusi_jenis_kerusakan.png` | Distribusi jenis kerusakan latih versus uji, hasil bagian 2. |
| `outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/(03a-05b)_*.png` | Grafik MAE per repeat dan prediksi OOF tiap model. |
| `outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/06_shap_distress_type_importance_<winner>.png` | Kontribusi jenis kerusakan, hasil bagian 7. |
| `outputs/pci-ml-26_n100_t0.2_s0.01_p0/shap/` | Seluruh keluaran numerik bagian 7. |

`.pipeline.lock` pada folder keluaran bukan artefak: berkas ini hanya
menandakan pipeline sedang berjalan dan dihapus di blok `finally`.
`notebook_output/` bukan katalog artefak CLI, melainkan `RUN_ROOT` pribadi
notebook yang diabaikan git dan berisi struktur `datasets/`, `models/`, dan
`outputs/` yang sama seperti root utama.

</div>

## Perilaku dan Reproduksibilitas

Pipeline tidak lagi menjalankan ulang seluruh tahap secara membabi buta.
`check_artifacts` membandingkan hash tiap artefak dengan `manifest.json`:
`complete` berhenti, `partial` menjalankan hanya stage yang tidak lengkap,
sedangkan `absent` atau `mismatch` menjalankan seluruh stage dan membersihkan
artefak stale. Manifest ditulis setelah stage selesai lewat berkas sementara
`manifest.json.tmp` yang dipindahkan secara atomik, sehingga crash di tengah
stage selalu terdeteksi pada pemeriksaan berikutnya. Lock
`O_CREAT|O_EXCL` mencegah dua proses CLI menulis artefak bersamaan. Notebook
berada di `RUN_ROOT` yang berbeda dan tidak memakai lock maupun manifest,
jadi tidak dapat memengaruhi status CLI.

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
