Buat dokumentasi teknis berbahasa Indonesia untuk repositori skripsi ini yang terdiri dari empat berkas Markdown:
1. `README.md` (di root direktori)
2. `docs/dataset.md`
3. `docs/pipeline.md`
4. `docs/results.md`

### Instruksi Kerja & Eksplorasi
- Lakukan eksplorasi pada kode sumber, konfigurasi proyek, notebook (`pci-ml-26.ipynb`), dan berkas keluaran eksperimen yang ada di repositori secara mandiri untuk mengumpulkan fakta teknis yang diperlukan (nama file, argumen CLI, dependensi, struktur kolom, metrik evaluasi, dan grafik).
- Gunakan berkas `catatan/Pipeline-Perhitungan-PCI.md` sebagai bahan rujukan utama untuk menyusun `docs/dataset.md`.
- Gunakan berkas `catatan/pipeline-explained.md` sebagai kerangka utama untuk menyusun `docs/pipeline.md`. Pertahankan garis besar dan tingkat kedalaman yang sudah ada pada berkas rujukan tersebut (tidak perlu diperpanjang atau dibuat terlalu detail); cukup selaraskan gaya bahasa, format penulisan, dan konsistensi terminologinya dengan dokumen lainnya.
- **JANGAN menghapus, memindahkan, atau mengubah isi folder `catatan/`.** Biarkan folder tersebut tetap utuh di lokasi asalnya, namun jangan cantumkan folder `catatan/` di dalam pohon direktori atau tautan pada dokumentasi publik (`README.md`, `docs/dataset.md`, `docs/pipeline.md`, `docs/results.md`).
- **Tanyakan terlebih dahulu** apabila terdapat informasi yang ambigu, berkas yang tidak ditemukan, atau keputusan penulisan/struktur yang perlu dikonfirmasi sebelum menuliskan hasil akhirnya.

---

### Aturan Konsistensi & Anti-Redundansi Antar-Dokumen
Pastikan keempat dokumen memiliki batasan cakupan yang jelas agar tidak terjadi pengulangan panjang atau pertentangan informasi (parameter, nama berkas, jumlah *fold*, nama model, dan argumen CLI harus seragam di semua berkas):
- **`README.md`** hanya memuat ringkasan eksekutif, struktur proyek, instalasi, dan perintah cepat menjalankan kode. Detail lanjutan diarahkan melalui tautan ke `docs/`.
- **`docs/dataset.md`** fokus pada asal-usul data mentah, perhitungan nilai PCI ASTM D6433, dan skema kolom file `.xlsx` sebelum masuk ke *pipeline* ML.
- **`docs/pipeline.md`** mengadaptasi garis besar dari `catatan/pipeline-explained.md` mengenai alur kerja *pipeline* dari input hingga output, dengan tingkat detail yang ringkas dan seragam dengan dokumen lain.
- **`docs/results.md`** fokus pada keluaran akhir eksperimen (angka metrik, grafik, pemilihan model terbaik, dan interpretasi nilai SHAP), tanpa mengulang penjelasan kode maupun cara perhitungan PCI.

---

### Spesifikasi Isi Masing-Masing Dokumen

#### 1. `README.md` (Fokus: Ringkas, Reproduksibilitas, Navigasi — maksimal ~150-200 baris)
- **Judul & Deskripsi Singkat:** Penjelasan 1 paragraf tentang pipeline *machine learning* berbasis data tabular untuk memprediksi nilai **Pavement Condition Index (PCI)** mengacu pada standar **ASTM D6433**, menggunakan skema *repeated stratified cross-validation* dan analisis SHAP.
- **Struktur Proyek:** Pohon direktori (*directory tree*) aktual dari repositori beserta deskripsi singkat tiap folder/berkas utama (tanpa menyertakan `catatan/`).
- **Prasyarat & Instalasi:**
  - Spesifikasi versi Python dan manajer paket `uv`.
  - Perintah instalasi `uv` untuk **Windows** (PowerShell) dan **Linux** (cURL/sh).
  - Langkah pemasangan dependensi proyek (`uv sync`) dan keterangan mengenai perintah pintasan `pci-ml` yang tersedia setelah instalasi.
- **Cara Menjalankan:**
  - Pintu masuk 1 (CLI): Perintah utama (`uv run python -m pci_ml.repeated_cv --stage all` atau `uv run pci-ml --stage all`), serta rincian singkat opsi `--stage` (`split`, `models`, `shap`) dan `--models` sesuai implementasi di kode.
  - Pintu masuk 2 (Notebook): Instruksi menjalankan `pci-ml-26.ipynb` menggunakan fitur **Run All** (tidak perlu menjelaskan isi per sel).
- **Dokumentasi Lanjutan:** Tautan relatif dan deskripsi 1 baris menuju:
  - `[Dokumentasi Dataset](docs/dataset.md)`
  - `[Alur Kerja Pipeline](docs/pipeline.md)`
  - `[Ringkasan Hasil Pipeline](docs/results.md)`

#### 2. `docs/dataset.md` (Fokus: Skema Data, Pembuatan Dataset PCI, Referensi)
- **Gambaran Umum Dataset:** Penjelasan format berkas input (`.xlsx`), sumber data mentah, jumlah baris/sampel, dan variabel target (nilai PCI berdasarkan ASTM D6433).
- **Proses Pembuatan Dataset:** Rangkuman tahapan pembentukan dataset dan perhitungan nilai PCI mengacu pada `catatan/Pipeline-Perhitungan-PCI.md`.
- **Kamus Variabel / Skema Kolom:** Tabel berisi daftar kolom fitur input (jenis dan tingkat keparahan kerusakan perkerasan jalan) serta variabel target, lengkap dengan tipe data dan satuannya.
- **Referensi:** Daftar referensi sumber data dan standar teknis yang tercantum di dalam `catatan/Pipeline-Perhitungan-PCI.md`.

#### 3. `docs/pipeline.md` (Fokus: Penyesuaian dari `catatan/pipeline-explained.md`)
- Mengikuti struktur dan garis besar yang sudah ada pada `catatan/pipeline-explained.md`
- Disesuaikan format heading, penamaan parameter/berkas, dan gaya bahasanya agar konsisten dengan `README.md`, `docs/dataset.md`, dan `docs/results.md`, tanpa menambah detail teknis yang berlebihan.

#### 4. `docs/results.md` (Fokus: Ringkasan Hasil — selaras dengan garis besar output di `pci-ml-26.ipynb`)
Susun bagian-bagian berikut mengikuti urutan penyajian hasil pada notebook `pci-ml-26.ipynb`:
- **Tabel Metrik Evaluasi:** Tabel perbandingan performa seluruh model yang dievaluasi menggunakan angka aktual dari hasil eksperimen.
- **Visualisasi Repeated Stratified CV:** Penjelasan singkat dan penyematan (*embed*) grafik *bar chart* perbandingan metrik antar-model serta *scatter plot* (prediksi vs. aktual) yang tersedia.
- **Model Terbaik:** Ringkasan objektif mengenai model dengan performa paling optimal dan konsistensinya lintas *fold*.
- **Analisis SHAP:** Penjelasan fitur/jenis kerusakan jalan yang paling dominan memengaruhi prediksi nilai PCI beserta penyematan grafik SHAP yang relevan.

---

### Gaya Bahasa & Aturan Penulisan
- **Gaya Penulisan:** Tulis dengan bahasa Indonesia yang lugas, teknis, formal, dan mengalir seperti tulisan mahasiswa S1 Teknik Sipil yang menyusun dokumentasi tugas akhir. Hindari bahasa pemasaran yang berlebihan atau penggunaan istilah yang terlalu tinggi/berbunga-bunga.
- **Tanpa Kata Ganti Orang:** Dilarang menggunakan kata ganti orang pertama maupun kedua (seperti *saya*, *kami*, *kita*, *Anda*, *kamu*). Gunakan kalimat pasif atau konstruksi langsung (contoh: *"Jalankan perintah berikut..."*, *"Pipeline dieksekusi menggunakan..."*).
- **Tautan & Gambar:** Pastikan seluruh tautan internal antar-dokumen (`README.md` $\leftrightarrow$ `docs/*.md`) dan penyematan gambar menggunakan jalur relatif yang valid dari lokasi masing-masing berkas `.md`.