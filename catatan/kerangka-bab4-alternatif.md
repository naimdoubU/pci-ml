# Kerangka Bab 4 Alternatif Berdasarkan Contoh Skripsi ML UNS

Berkas ini adalah kerangka alternatif Bab 4 untuk proyek PCI, disusun
mengikuti pola contoh Bab 4 skripsi machine learning lain di universitas
yang sama, kemudian disesuaikan dengan metode dan hasil aktual proyek ini.
Berkas ini tidak menggantikan outline-revisi-skripsi.md. Kedua kerangka
dibandingkan oleh penulis sebelum penetapan struktur final Bab 4.
Isi berkas berupa kerangka poin-poin, bukan draf paragraf.

## BAB 4 ANALISIS DAN PEMBAHASAN DATA

Struktur mengikuti contoh: hasil pengamatan, persiapan data, pengolahan
data, analisis data (pemodelan, perbandingan, fitur paling berpengaruh,
evaluasi, implikasi). Penyesuaian terhadap contoh dicatat pada keterangan
tiap subbab.

### 4.1 Hasil Pengamatan Data

- Gambaran awal dataset: 1.177 segmen pada 34 ruas jalan dari 33 sumber
  skripsi dan penelitian terdahulu, dengan PCI sebagai variabel target.
- Distribusi awal yang disajikan: jumlah segmen per kategori PCI dan
  keberadaan plateau PCI = 100 sebanyak 146 segmen.
- Penegasan ruang lingkup data: data sekunder hasil survei visual yang
  disusun ulang menjadi format tabular, tanpa survei lapangan baru.
- Struktur visualisasi pada subbab berikutnya dinyatakan di muka:
  distribusi kerusakan, grafik performa repeated CV, dan grafik SHAP.

### 4.2 Persiapan Data

Bagian ini mengikuti pola contoh (pustaka, pembacaan dataset, struktur
data, nilai kosong), tetapi isi kode operasional yang bersifat langkah
program dipersingkat karena rincian metode telah berada pada Bab 3.

#### 4.2.1 Pustaka yang Digunakan

- Daftar pustaka dipakai per kelompok tugas: pandas dan NumPy untuk data,
  scikit-learn untuk RF dan metrik, XGBoost untuk gradient boosting,
  PyTorch untuk ANN, SHAP untuk interpretasi, matplotlib dan seaborn
  untuk grafik.
- Poin ini cukup satu paragraf pendek dan tabel nama pustaka bila perlu.
  Listing kode impor tidak dimuat pada badan Bab 4.

#### 4.2.2 Pembacaan Dataset

- Berkas masukan adalah datasets/pci-ml-26.xlsx (sheet ML-Input, nilai
  statis hasil ekspor workbook MASTER-PCI-ML26.xlsx).
- Pemeriksaan awal yang dilaporkan: jumlah baris (1.177) dan kolom (60).
- Perbedaan dari contoh: tidak ada tautan Google Drive dan tidak ada
  data augmentasi pada proyek ini.

#### 4.2.3 Struktur Data dan Tipe Kolom

- Kolom identitas: ROAD_NAME, ROAD_ID, SEGMENT_ID (teks).
- Kolom luas: SEGMENT_AREA (numerik, m2).
- Fitur: 55 kolom kuantitas kerusakan (numerik), terdiri atas 18 jenis
  bertingkat L/M/H dan POLISH_AGG tanpa tingkatan.
- Target: PCI (numerik, skala 0 sampai 100).

#### 4.2.4 Penanganan Nilai Kosong dan Pembersihan

- Hasil pemeriksaan aktual dilaporkan apa adanya sesuai data: duplikat,
  baris tanpa PCI atau SEGMENT_AREA, dan luas nol atau negatif.
- Penanganan yang dipakai sistem dijelaskan tanpa klaim penghapusan
  outlier statistik dan tanpa imputasi mean.
- Nilai kosong pada fitur kerusakan diisi 0 sesuai implementasi.

### 4.3 Pengolahan Data

#### 4.3.1 Pembagian Data Latih dan Data Uji

- Metode group split per ROAD_ID dengan seed terpilih 39.
- Tiga kriteria kelayakan: proporsi uji 20% ± 1%, tidak ada fitur yang
  hanya muncul di uji, dan uji memuat ruas ber-PCI 0.
- Hasil akhir: 939 segmen latih dari 27 ruas dan 238 segmen uji dari
  7 ruas.
- Penjelasan leakage satu paragraf: segmen satu ruas tidak pernah terbagi
  antara latih dan uji.

#### 4.3.2 Konversi Density dan Fitur Agregat

- Rumus density: kuantitas kerusakan dibagi SEGMENT_AREA, dibatasi
  0 sampai 1.
- Empat fitur agregat yang dibuat: TOTAL_DENSITY, TOTAL_L, TOTAL_M,
  TOTAL_H.
- Hasil akhir: 59 fitur model dari 55 kolom mentah.

#### 4.3.3 Distribusi Jenis Kerusakan Latih versus Uji

- Grafik distribusi jenis kerusakan data latih dan data uji ditempatkan
  di sini sebagai visual eksplorasi sebelum pemodelan, mengikuti posisi
  heatmap pada contoh.
- Isi interpretasi dibatasi pada pola yang terlihat: jenis dominan dan
  keseimbangan tingkat keparahan antar sisi pembagian.
- Catatan opsional: analisis korelasi antar satu fitur dengan PCI dapat
  dimuat sebagai subbab kecil bila diperlukan, dengan heatmap terbatas
  pada jenis dominan saja, bukan seluruh 59 fitur, dan bahasa asosiasi
  bukan sebab akibat.

#### 4.3.4 Hal yang Sengaja Tidak Dilakukan

- Augmentasi data tidak diterapkan. Interpolasi dan sintesis statistik
  pada contoh tidak diadopsi karena berisiko mengubah makna kuantitas
  kerusakan dan menimbulkan kebocoran antar fold.
- Penghapusan outlier statistik tidak diterapkan.

### 4.4 Analisis Data

#### 4.4.1 Tuning Hyperparameter

- Ringkasan metode singkat: random search 20 kandidat, ParameterSampler,
  seed tetap, evaluasi pada fold pertama repeated CV.
- Tabel parameter terpilih tiap model.
- Catatan pembahasan: skor tuning ANN terbaik tidak otomatis berarti
  model terbaik pada evaluasi penuh.

#### 4.4.2 Prediksi dengan RF, XGBoost, dan ANN

- Langkah ringkas pemodelan: pelatihan fold, prediksi out-of-fold,
  final fit pada seluruh data latih, prediksi data uji.
- Model final disimpan dengan format asli tiap algoritma
  (.joblib, .ubj, .pt).
- Detail parameter pelatihan per model dirujuk ke Bab 3 agar tidak
  berulang.

#### 4.4.3 Perbandingan Model Algoritme

- Protokol yang dipakai dinyatakan sekali secara eksplisit: Repeated
  Stratified Group Cross-Validation 5 fold x 10 repeat, seed 42.
- Tabel metrik agregat ketiga model dan jumlah kemenangan repeat.
- Grafik performa per model dibaca per panel: batang MAE per repeat di
  kiri dan scatter out-of-fold repeat median di kanan.
- Angka rata-rata pada tabel wajib dihitung ulang dari nilai per repeat
  sebelum naskah difinalkan. Pelajaran dari contoh: rata-rata yang tidak
  cocok dengan baris fold di atasnya mudah ditemukan penguji.

#### 4.4.4 Pemilihan Model Terbaik

- Penerapan aturan 1-SE dengan angka aktual:
  kandidat awal XGBoost 4.399, standard error 0.057, batas 4.456.
- ANN dan RF berada di luar batas, sehingga penyeimbang tidak dipakai.
- Data uji ditegaskan tidak ikut dalam pemilihan model dalam bentuk apa
  pun.

#### 4.4.5 Pola Error per Bin PCI

- Tabel MAE per bin PCI (0-20, 20-40, 40-60, 60-80, 80-100, dan 100).
- Penekanan pada dua temuan: error terbesar pada bin 0-20 untuk semua
  model, dan kelemahan khas ANN pada bin tepat 100.
- Variasi error antar ruas disebut sebagai bagian dari keterbatasan
  generalisasi.

#### 4.4.6 Fitur yang Paling Berpengaruh untuk Akurasi Prediksi

Bagian ini mengikuti posisi feature importance pada contoh, dengan
pergantian metode menjadi SHAP agar ukuran kepentingan seragam lintas
algoritme.

- Penjelasan singkat nilai SHAP aditif, baseline 100.20, dan mean
  absolute SHAP sebagai ukuran global.
- Grafik batang SHAP model terpilih.
- Tabel peringkat jenis kerusakan teratas beserta arah pengaruh.
- Tabel terpisah untuk empat fitur agregat beserta catatan tumpang
  tindih hitungannya.
- Penjelasan kelayakan fisik dua jenis teratas (Gator Crack dan
  Potholes) dan peringatan kausal untuk arah positif LT_CRACK.

#### 4.4.7 Evaluasi Kinerja Model pada Data Uji

- Tabel Test MAE, RMSE, dan R² ketiga model final.
- Pembahasan selisih CV dan uji dikaitkan dengan komposisi 7 ruas uji.
- Peringatan eksplisit: metrik uji adalah evaluasi akhir, bukan dasar
  pemilihan model, agar tidak mengulang kekeliruan aturan seleksi pada
  kerangka yang lebih lama.

#### 4.4.8 Implikasi Hasil Penelitian

- Implikasi praktis yang terukur: penyaringan prioritas penanganan
  berdasarkan kategori PCI prediksi, dengan verifikasi lapangan sebelum
  keputusan penanganan dirinci.
- Implikasi metodologis: validasi per ruas jalan dan pengulangan 10 kali
  memberi estimasi variabilitas yang dapat dipertanggungjawabkan.
- Klaim yang dihindari: penghematan waktu dan biaya yang tidak diukur,
  serta penggantian survei PCI oleh prediksi model.

## Perbedaan Kerangka Alternatif Ini dari Kerangka Sebelumnya

- Struktur permukaan mengikuti contoh: pengamatan, persiapan, pengolahan,
  analisis, implikasi, dengan sub-subbab persiapan data ala contoh.
- Isi metodologi tetap memakai fakta proyek PCI: tanpa augmentasi, tanpa
  imputasi mean, tanpa outlier removal, dan tanpa pemilihan model dari
  data uji.
- Korelasi ditempatkan sebagai subbab opsional yang kecil, bukan analisis
  utama, karena SHAP adalah alat interpretasi utama proyek ini.
- Perbandingan model dan evaluasi akhir dipisahkan secara eksplisit agar
  tidak terjadi pengulangan metrik dan kesimpulan seperti pada contoh.
