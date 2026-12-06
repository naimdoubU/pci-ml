# Outline Revisi Skripsi: Daftar Periksa dan Kerangka Bab 4-5

Berkas ini berisi daftar pekerjaan revisi naskah skripsi berdasarkan
pemeriksaan draf saat ini, beserta kerangka subbab Bab 4 dan Bab 5.
Isi berupa poin-poin pekerjaan dan kerangka, bukan draf paragraf.
Sumber kebenaran setiap angka dan metode adalah kode sumber, notebook,
dan artefak hasil run terverifikasi pada repositori. Tanda [x] diisi
setelah perubahan diterapkan pada naskah.

## 1. Daftar Periksa Revisi per Bab

### Bab 1 Pendahuluan

- [ ] Luruskan frasa perbandingan ML terhadap perhitungan manual: ML
  memprediksi nilai PCI yang dihitung manual, akurasi diukur sebagai
  error terhadap nilai tersebut.
- [ ] Hapus klaim efisiensi dan penghematan waktu yang belum diukur dari
  latar belakang dan manfaat. Batasi manfaat pada akurasi prediksi dan
  kegunaan penyaringan prioritas penanganan.
- [ ] Sesuaikan rumusan masalah kedua dengan jawaban SHAP pada level
  jenis kerusakan dan fitur agregat. Level tingkat keparahan per kolom
  disebut hanya bila tabel nilai SHAP per segmen dipakai sebagai rincian.

### Bab 2 Tinjauan Pustaka

- [ ] Ganti landasan K-Fold biasa dengan group split per ruas jalan,
  stratifikasi bin PCI, dan repeated cross-validation. Jelaskan leakage
  antar segmen satu ruas sebagai alasan utama.
- [ ] Perbaiki uraian Random Forest: pohon RF bukan weak learner dan
  tidak dibangun berurutan untuk memperbaiki error. Koreksi error
  berurutan adalah ciri boosting pada XGBoost.
- [ ] Perbaiki teori SHAP: nilai Shapley, sifat aditif
  (baseline + jumlah kontribusi = prediksi), perbedaan kepentingan lokal
  dan global, serta mean absolute SHAP. Hapus penjelasan SHAP versi
  sekadar mengeluarkan variabel.
- [ ] Padatkan 19 tabel keparahan kerusakan: tabel ringkas semua jenis
  pada badan bab, uraian panjang hanya untuk jenis dominan (Gator Crack,
  Potholes, Rutting). Tabel lengkap dipindah ke lampiran bila dipertahankan.
- [ ] Tambahkan landasan yang belum ada: random search tuning, aturan
  1-SE, nested cross-validation sebagai konsep pembanding, dan feature
  engineering density.
- [ ] Periksa kembali klaim pada tabel penelitian terdahulu terhadap
  sumber aslinya, terutama angka R², RMSE, dan MAE yang dikutip.

### Bab 3 Metode Penelitian

- [ ] Ganti 32 ruas menjadi 34 ruas pada bagian Umum dan Lokasi Penelitian,
  konsisten dengan Tabel 3.1 (R001 sampai R034).
- [ ] Ganti 1.129 segmen menjadi 1.177 segmen pada bagian Data Penelitian.
- [ ] Ganti nama variabel AREA menjadi SEGMENT_AREA pada Tabel 3.2.
- [ ] Hapus klaim menghilangkan outlier. Ganti dengan langkah pembersihan
  aktual: buang duplikat, buang baris tanpa PCI atau SEGMENT_AREA, buang
  luas nol, batasi PCI 0 sampai 100, isi nilai kosong fitur dengan 0.
- [ ] Tambahkan langkah konversi density untuk pemodelan dan pembuatan
  empat fitur agregat ke diagram alir dan tahapan penelitian.
- [ ] Ganti aturan seleksi model secara menyeluruh: rata-rata MAE repeated
  cross-validation dengan aturan 1-SE. Hapus aturan penentuan dari RMSE
  data uji karena data uji tidak boleh dipakai memilih model.
- [ ] Jelaskan pembagian split secara benar: GroupShuffleSplit per ruas,
  seed valid pertama, tiga kriteria kelayakan, hasil akhir 939 latih dan
  238 uji.
- [ ] Tegaskan ANN adalah multilayer perceptron berbasis PyTorch, bukan
  MLP bawaan scikit-learn. Sebutkan standardisasi, dropout, Adam, dan
  early stopping sebagai bagian metode.
- [ ] Lengkapi Tabel 3.3 Jadwal Penelitian yang sel-sel bulannya masih
  kosong, atau hapus tabel bila jadwal tidak dipakai.

### Daftar Pustaka

- [ ] Rapikan seluruh entri ke format APA edisi ke-7: judul sentence case,
  urutan alfabetis, tanpa nomor urut.
- [ ] Hapus deskriptor ekspor Zotero dalam kurung siku, misalnya [Other],
  [Thesis], dan [Undergraduate], dari semua entri skripsi.
- [ ] Perbaiki typo judul sumber: PEVEMENT menjadi Pavement (dua entri),
  CONDITIONAL menjadi Condition, MENGUNAKAN menjadi Menggunakan, dan
  PENILIAN menjadi Penilaian.
- [ ] Samakan penulisan nama dan tahun pada kutipan dalam teks dengan
  daftar pustaka, termasuk Chen dan Guestrin untuk XGBoost.
- [ ] Pastikan setiap kutipan dalam teks memiliki entri daftar pustaka dan
  setiap entri daftar pustaka benar-benar dikutip.

### Konsistensi Akhir Naskah

- [ ] Periksa ulang seluruh angka kunci di semua bab: 1.177 segmen,
  34 ruas, 59 fitur, pembagian 939/238, seed split 39, 5 fold x
  10 repeat, seed CV 42.
- [ ] Hapus angka usang dari draf mana pun: 32 ruas, 1.129 segmen.
- [ ] Bangun ulang Daftar Isi, Daftar Gambar, dan Daftar Tabel setelah
  Bab 4 dan Bab 5 selesai, karena nomor gambar dan tabel berubah.
- [ ] Penomoran bab, subbab, gambar, tabel, dan persamaan diperiksa
  berurutan tanpa lompatan dan tanpa duplikasi nomor.

## 2. Kerangka Bab 4: Analisis dan Pembahasan

Urutan subbab mengikuti urutan penyajian hasil pada notebook.

### 4.1 Karakteristik Data dan Pembagian Data

- Distribusi kategori PCI seluruh data dalam tabel atau gambar.
- Fakta plateau: 146 segmen ber-PCI tepat 100 dan 22 segmen ber-PCI 0.
- Hasil pembagian: 939 latih dari 27 ruas dan 238 uji dari 7 ruas,
  seed 39, beserta ketiga kriteria kelayakan split.

### 4.2 Hasil Tuning Hyperparameter

- Tabel parameter terpilih RF, XGBoost, dan ANN beserta skor tuning.
- Pembahasan singkat: ANN mencatat skor tuning terbaik (4.444) tetapi
  bukan yang terbaik pada evaluasi penuh, karena tuning hanya memakai
  satu repeat.

### 4.3 Performa Repeated Cross-Validation per Model

- Tabel metrik agregat: CV MAE mean ± SD, CI95, CV RMSE, CV R², dan
  jumlah kemenangan repeat.
- Grafik performa RF, XGBoost, dan ANN (panel batang MAE per repeat dan
  scatter out-of-fold repeat median).
- Rentang MAE per repeat tiap model sebagai bukti konsistensi.

### 4.4 Pemilihan Model Terbaik

- Langkah penerapan aturan 1-SE dengan angka aktual: kandidat awal
  4.399, standard error 0.057, batas 4.456, selisih terhadap ANN 0.684.
- Penegasan bahwa data uji tidak ikut memilih model.

### 4.5 Pola Error per Bin PCI dan per Ruas

- Tabel MAE per bin PCI untuk ketiga model.
- Titik tekan: bin 0-20 dengan error terbesar pada semua model; bin 100
  yang mudah bagi tree tetapi menjadi kelemahan khas ANN.
- Variasi error antar ruas sebagai catatan generalisasi.

### 4.6 Pembahasan Perbandingan Algoritme

- Alasan XGBoost unggul pada data tabular ini.
- Alasan ANN berada di tengah: variansi antar repeat tertinggi dan lemah
  pada plateau PCI = 100.
- Alasan RF stabil tetapi bias lebih tinggi.
- Penjelasan mengapa Test MAE lebih rendah daripada CV MAE, termasuk
  komposisi 7 ruas uji, tanpa mengklaim kebocoran data.
- Batas generalisasi: kesimpulan terikat pada satu dataset dan satu karakter
  ruas, bukan peringkat universal algoritme.

### 4.7 Interpretasi SHAP

- Grafik batang SHAP model terpilih dan tabel peringkat teratas.
- Kelayakan fisik Gator Crack dan Potholes sebagai dua teratas.
- Pembahasan arah, khususnya LT_CRACK berarah positif yang tidak boleh
  dibaca sebagai perbaikan kondisi fisik.
- Fitur agregat dilaporkan terpisah dengan penjelasan tumpang tindih
  hitungannya terhadap fitur mentah.
- Batasan SHAP dinyatakan eksplisit: yang dijelaskan adalah perilaku
  model, bukan sebab fisik kerusakan di lapangan.

## 3. Kerangka Bab 5: Kesimpulan dan Saran

### 5.1 Kesimpulan

- Kesimpulan 1 (akurasi): XGBoost terpilih dengan CV MAE 4.399 ± 0.179,
  memenangkan 9 dari 10 repeat, dan mencatat Test MAE 2.905, Test RMSE
  4.909, Test R² 0.960.
- Kesimpulan 2 (metode validasi): validasi berulang per ruas jalan memberi
  estimasi kinerja yang tidak bergantung pada satu pembagian kebetulan.
- Kesimpulan 3 (faktor dominan): GATOR_CRACK dan POTHOLES adalah jenis
  kerusakan dengan kontribusi SHAP terbesar terhadap prediksi PCI.
- Kesimpulan 4 (kelemahan terukur): error terbesar terjadi pada segmen
  PCI rendah, dan segmen tanpa kerusakan diprediksi sangat akurat oleh
  model tree.
- Setiap butir kesimpulan terikat langsung pada satu rumusan masalah dan
  satu subbab Bab 4.

### 5.2 Keterbatasan Penelitian

- Keterbatasan data: 34 ruas keseluruhan, 7 ruas uji, satu wilayah dan
  satu periode survei, distribusi tidak seimbang ke PCI tinggi.
- Keterbatasan metode: tuning 20 kandidat pada satu repeat, tanpa nested
  cross-validation, tanpa interval ketidakpastian per prediksi.
- Keterbatasan model: ANN bervariasi antar repeat dan lemah di plateau
  PCI = 100; SHAP pada fitur berkorelasi tidak bersifat kausal.
- Keterbatasan terapan: prediksi mewarisi error survei asal dan error
  regresi, sehingga tetap memerlukan verifikasi lapangan sebelum
  keputusan penanganan.

### 5.3 Saran

- Saran 1: menambah ruas, wilayah, dan periode survei tersedia untuk
  validasi eksternal.
- Saran 2: memakai nested cross-validation untuk melaporkan kinerja
  prosedur tuning secara keseluruhan.
- Saran 3: memodelkan plateau PCI = 100 secara eksplisit, misalnya model
  dua tahap.
- Saran 4: menilai ensemble dan kalibrasi prediksi, dengan evaluasi error
  per bin PCI dan per ruas sebagai metrik pendamping wajib.
- Saran 5: menyertakan interval ketidakpastian per prediksi untuk
  mendukung prioritas penanganan berbasis risiko.
- Setiap butir saran dipasangkan dengan satu keterbatasan pada subbab 5.2
  dan tidak memuat pekerjaan yang bertentangan dengan batasan masalah.

## 4. Urutan Pengerjaan yang Disarankan

- [ ] Bab 3: perbaiki angka, nama variabel, langkah preprocessing, dan
  aturan seleksi terlebih dahulu karena menjadi acuan Bab 4.
- [ ] Bab 2: sesuaikan landasan validasi, teori algoritme, dan SHAP
  dengan metode aktual.
- [ ] Bab 1: sesuaikan latar belakang, rumusan masalah, tujuan, dan
  manfaat dengan hasil akhir.
- [ ] Bab 4: tulis mengikuti kerangka Bagian 2 berkas ini dari artefak
  yang terverifikasi.
- [ ] Bab 5: tulis mengikuti kerangka Bagian 3 berkas ini.
- [ ] Daftar Pustaka: rapikan ke format APA dan periksa kesesuaian
  kutipan dalam teks.
- [ ] Terakhir: bangun ulang daftar isi, daftar gambar, dan daftar tabel,
  lalu periksa konsistensi angka akhir.
