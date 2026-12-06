# Bahan Skripsi: Konsep untuk Bab 2, Bab 4, dan Bab 5

Berkas ini adalah bahan input penyusunan skripsi penelitian PCI-ML.
Versi ringkas untuk dibaca penulis terdapat pada konsep-pipeline.md.
Berkas ini memetakan konsep ke kebutuhan tiga bab: landasan teori pada
Bab 2, analisis dan pembahasan pada Bab 4, serta kesimpulan dan saran
pada Bab 5. Setiap konsep dicantumkan dalam bentuk poin yang siap
diuraikan menjadi paragraf naskah, bukan naskah final.

## 0. Koreksi terhadap Draf Naskah Saat Ini

Bagian ini dicatat dari pemeriksaan draf skripsi (Bab 1 sampai Bab 3,
daftar pustaka, dan Bab 4 yang masih kosong). Penyesuaian berikut
diwajibkan agar naskah lanjutan tidak mewarisi kesalahan draf. Fakta
pembanding selalu diambil dari kode, notebook, dan artefak hasil run
yang terverifikasi.

### Koreksi Bab 1 Pendahuluan

- Frasa yang membandingkan akurasi ML terhadap perhitungan manual perlu
  diluruskan: ML memprediksi nilai PCI yang telah dihitung manual sesuai
  ASTM D6433, dan akurasi diukur dari error terhadap nilai manual tersebut.
  ML bukan metode pesaing yang kebenarannya berdiri sendiri.
- Klaim efisiensi dibandingkan metode manual belum diukur pada penelitian
  ini. Pernyataan manfaat cukup dibatasi pada akurasi prediksi dan
  kegunaan penyaringan prioritas, tanpa klaim penghematan waktu terukur.
- Rumusan masalah kedua menanyakan kontributor jenis dan tingkat
  keparahan. Jawaban pada Bab 4 tersedia pada level jenis kerusakan
  (agregasi tiga tingkat keparahan) dan fitur agregat. Kontribusi per kolom
  tingkat keparahan tersedia pada tabel nilai SHAP per segmen apabila
  diperlukan sebagai rincian tambahan.

### Koreksi Bab 2 Tinjauan Pustaka

- Uraian K-Fold cross validation biasa di draf belum memadai. Landasan
  teori yang relevan adalah group split per ruas jalan, stratified per bin
  PCI, dan repeated cross-validation, karena ketiganya adalah metode yang
  benar-benar dipakai. Ilustrasi 5-fold per baris perlu diganti atau
  dilengkapi penjelasan leakage per ruas.
- Pernyataan bahwa ensemble melatih banyak weak learner tidak akurat untuk
  Random Forest. Pohon RF adalah learner yang kuat dan tidak dibangun
  untuk memperbaiki error pohon sebelumnya; koreksi berurutan adalah ciri
  boosting (XGBoost), bukan RF.
- Penjelasan mekanisme SHAP pada draf terlalu sederhana dan keliru arah:
  SHAP bukan sekadar membandingkan prediksi dengan dan tanpa satu variabel.
  Landasan teori harus memuat nilai Shapley, sifat aditif
  baseline + jumlah kontribusi = prediksi, perbedaan kepentingan lokal
  dan global, serta peran mean absolute SHAP.
- Sembilan belas tabel keparahan kerusakan memenuhi Bab 2 secara
  berlebihan. Usulan perapihan: tabel ringkas semua jenis pada badan Bab 2,
  dengan uraian panjang hanya untuk jenis dominan hasil SHAP. Tabel
  keparahan lengkap dapat dipindah ke lampiran bila diperlukan penguji.

### Koreksi Bab 3 Metode Penelitian

- Jumlah ruas yang benar adalah 34 ruas (R001 sampai R034 pada Tabel 3.1
  draf sendiri). Penyebutan 32 ruas pada bagian Umum dan Lokasi Penelitian
  tidak konsisten dan harus diganti.
- Jumlah segmen yang benar adalah 1.177 segmen. Angka 1.129 segmen pada
  bagian Data Penelitian tidak cocok dengan berkas masukan maupun hasil
  pembagian 939 latih dan 238 uji, sehingga tidak dipakai.
- Nama kolom luas segmen yang benar adalah SEGMENT_AREA, bukan AREA.
  Tabel variabel penelitian perlu disesuaikan sampai nama variabel PCI.
- Tahap pra-pemrosesan tidak menghilangkan outlier secara statistik.
  Pembersihan aktual hanya membuang duplikat, baris tanpa PCI atau tanpa
  SEGMENT_AREA, baris dengan luas nol atau negatif, membatasi PCI pada
  0 sampai 100, dan mengisi nilai kosong fitur dengan 0.
- Alur metode belum memuat pembuatan fitur density untuk pemodelan dan
  empat fitur agregat. Keduanya wajib ditambahkan karena merupakan fitur
  yang benar-benar dipakai model.
- Aturan seleksi model pada draf salah: penyebutan RMSE data uji sebagai
  penentu utama berarti memilih model memakai data uji. Aturan yang
  benar adalah rata-rata MAE repeated cross-validation dengan aturan
  1-SE, dan data uji tidak dipakai untuk memilih model dalam bentuk apa
  pun.
- Penamaan dependensi perlu presisi: ANN di proyek ini adalah multilayer
  perceptron buatan sendiri berbasis PyTorch, bukan MLP bawaan
  scikit-learn.

### Koreksi Bab 4 dan Bab 5

- Bab 4 pada draf masih kosong berupa judul saja. Seluruh isi Bab 4
  disusun baru dari bahan Bagian 3 berkas ini, mengikuti urutan penyajian
  notebook: distribusi data, tuning, repeated CV per model, perbandingan,
  dan SHAP.
- Bab 5 belum ada pada draf. Kesimpulan disusun hanya dari klaim yang
  didukung angka pada Bagian 4.1, dan saran disusun dari pemetaan
  keterbatasan pada Bagian 4.3, tanpa klaim efisiensi waktu atau
  penghematan biaya yang tidak diukur.

### Koreksi Daftar Pustaka

- Daftar pustaka draf masih memakai format ekspor lama: judul kapital
  penuh, label jenis dokumen dalam kurung siku seperti [Other] dan
  [Thesis], serta beberapa typo judul (PEVEMENT, CONDITIONAL, PENILIAN,
  MENGUNAKAN). Format mengikuti keputusan pada dokumentasi dataset:
  entri sumber data memakai format APA edisi ke-7 tanpa deskriptor
  kurung siku, dan typo judul diperbaiki.
- Entri jurnal dan buku pendukung teori (antara lain studi ML-PCI Ali,
  Santos, Issa, dan Lin, referensi cross-validation Lumumba, serta
  Lundberg dan Lee untuk SHAP) dirapikan ke format APA yang sama agar
  konsisten.

## 1. Peta Konsep ke Bab Skripsi

| Konsep | Bab 2: Tinjauan Pustaka | Bab 4: Analisis dan Pembahasan | Bab 5: Kesimpulan dan Saran |
|---|---|---|---|
| PCI dan ASTM D6433 | Definisi, density, deduct value, TDV, CDV, kategori | Asal-usul target dan keterbatasan pengukuran | Batasan generalisasi hasil prediksi |
| Jenis kerusakan aspal | Ragam jenis dan tingkat keparahan | Kelayakan fisik temuan SHAP | Saran pemantauan jenis kerusakan dominan |
| Validasi per ruas jalan | Leakage, group split, stratified, repeated CV | Penerapan pada 34 ruas dan variabilitas antar repeat | Saran menambah ruas dan validasi eksternal |
| Metrik error | MAE, RMSE, R², standard error | Perbandingan model dan pola error per bin PCI | Kesimpulan kinerja dan batas ketidakpastian |
| Tuning dan seleksi model | Random search, aturan 1-SE | Hasil tuning dan penerapan 1-SE pada angka aktual | Keterbatasan pencarian 20 kandidat |
| RF, XGBoost, ANN | Cara kerja dan karakter tiap algoritme | Penjelasan relatif kinerja pada data tabular ini | Arah pengembangan model |
| Feature engineering | Alasan density dan fitur agregat | Peran fitur agregat pada model dan SHAP | Catatan kolinearitas |
| SHAP | Nilai Shapley dan atribusi aditif | Peringkat kepentingan dan arah pengaruh | Batasan interpretasi kausal |

## 2. Bahan untuk Bab 2: Tinjauan Pustaka

### 2.1 PCI dan ASTM D6433

- PCI adalah indeks numerik 0 sampai 100 untuk kondisi perkerasan,
  dengan 100 berarti tanpa kerusakan dan 0 berarti gagal.
- Density suatu kerusakan adalah kuantitas kerusakan dibagi luas unit
  sampel (SEGMENT_AREA). Density membuat segmen berlainan luas dapat
  dibandingkan.
- Setiap density dikonversikan menjadi deduct value (DV) melalui kurva
  deduct khas tiap jenis dan tingkat kerusakan.
- Jumlah DV yang dihitung penuh dibatasi m = 1 + (9/98) x (100 - HDV),
  dengan HDV adalah DV terbesar dan m maksimum 10.
- TDV adalah jumlah m DV terbesar ditambah bagian fraksional dari DV
  berikutnya. Nilai q adalah banyaknya DV di atas 2,0, dibatasi 1 sampai 7.
- CDV diperoleh dari kurva koreksi berdasarkan pasangan (TDV, q).
  Prosedur diiterasi dengan menurunkan DV terkecil di atas 2,0 menjadi 2,0
  sampai q = 1, lalu CDV maksimum dari seluruh iterasi dipakai.
- PCI akhir adalah 100 - CDV maksimum. Skala PCI dibagi menjadi tujuh
  kategori dari Failed sampai Good.

### 2.2 Jenis Kerusakan Perkerasan Aspal

- Kerusakan dikelompokkan menurut wujudnya, antara lain retak, deformasi
  permukaan, pelepasan material, dan tambalan. Dataset proyek memuat 19
  jenis kerusakan.
- Setiap jenis dinilai menurut tingkat keparahan rendah (L), sedang (M),
  dan tinggi (H), kecuali POLISH_AGG yang tidak bertingkat.
- Jenis yang relevan untuk pembahasan hasil meliputi GATOR_CRACK (retak
  kulit buaya, umumnya berkaitan kelelahan struktur), POTHOLES (lubang,
  kerusakan lanjut), RUTTING (alur roda akibat deformasi), LT_CRACK
  (retak memanjang dan melintang), EDGE_CRACK (retak tepi), PATCHING
  (tambalan), dan RAVELLING (pelepasan agregat permukaan).
- Tingkat keparahan dan kuantitas sama-sama penting: kerusakan ringan
  yang luas dan kerusakan berat yang setempat dapat menghasilkan density
  serupa tetapi makna struktural berbeda.

### 2.3 Machine Learning untuk Regresi Tabular

- Supervised learning mempelajari pemetaan dari sekumpulan fitur numerik
  ke target kontinu berdasarkan contoh berlabel.
- Data tabular dengan fitur heterogen dan interaksi nonlinier umumnya
  ditangani baik oleh model berbasis pohon. ANN menuntut lebih banyak
  data dan penyiapan skala fitur.
- Target pada proyek ini adalah nilai PCI, sehingga tugasnya adalah
  regresi, bukan klasifikasi kategori kondisi.

### 2.4 Random Forest

- Random Forest membangun banyak decision tree secara paralel.
- Setiap pohon dilatih pada sampel bootstrap dari data latih, dan pada
  setiap node hanya sebagian fitur yang dipertimbangkan
  (max_features, diatur sebagai fraksi).
- Prediksi akhir adalah rata-rata prediksi seluruh pohon. Pengrata-rataan
  menurunkan variansi tanpa menaikkan bias secara berarti.
- Parameter pengendali utama adalah n_estimators, max_depth,
  min_samples_split, min_samples_leaf, dan max_samples.

### 2.5 XGBoost

- Gradient boosting membangun pohon secara berurutan. Setiap pohon baru
  difit pada residual gabungan pohon sebelumnya berdasarkan gradien dan
  hessian loss.
- Learning rate memperkecil kontribusi tiap pohon baru. Kedalaman pohon,
  gamma, min_child_weight, dan reg_lambda membatasi kompleksitas model.
- Subsample dan colsample_bytree memakai sebagian baris dan fitur pada
  setiap pohon untuk mengurangi korelasi antar pohon.
- Karena koreksi error dilakukan bertahap, boosting dapat menangkap
  interaksi fitur yang kompleks, tetapi lebih rentan menyesuaikan diri
  pada noise bila regularisasi lemah.

### 2.6 Artificial Neural Network

- ANN dengan beberapa lapisan tersembunyi (multilayer perceptron) mengubah
  fitur melalui transformasi linear dan fungsi aktivasi berlapis, misalnya
  relu atau tanh, sampai satu keluaran regresi.
- Backpropagation menghitung gradien dengan rantai aturan terhadap semua
  bobot, dan optimizer Adam memperbarui bobot secara adaptif.
- Dropout menonaktifkan sebagian neuron secara acak selama pelatihan
  sebagai bentuk regularisasi.
- Standardisasi fitur dan target diperlukan karena skala fitur yang sangat
  berbeda memperlambat dan mengganggu pelatihan. Pada proyek ini
  standardisasi disimpan di dalam model dan dibalik saat prediksi.
- Early stopping menghentikan pelatihan ketika error validasi berhenti
  membaik selama patience epoch, lalu bobot terbaik dipakai kembali.

### 2.7 Validasi Model dan Leakage

- Data latih, data validasi tuning, fold cross-validation, dan data uji
  memiliki peran berbeda dan tidak boleh dicampur.
- Leakage adalah kebocoran informasi dari data uji atau dari fold yang
  ditahan ke proses pelatihan, sehingga skor evaluasi menjadi optimistis.
- Group split mencegah leakage berbasis kelompok: seluruh segmen dari satu
  ruas jalan selalu berada pada satu sisi pembagian.
- Stratified group split additionally menjaga sebaran bin PCI seimbang
  antar fold di samping keutuhan kelompok ruas.
- Repeated cross-validation mengulang pembagian sebanyak beberapa repeat
  untuk mengukur variabilitas skor, bukan hanya nilai skor tunggal.
- Standard error antar repeat mengukur ketidakpastian rata-rata skor.
  Interval kepercayaan 95% dapat dihitung sebagai mean ± 1,96 x standard
  error.
- Nested cross-validation adalah bentuk lanjutan di mana evaluasi kinerja
  prosedur tuning dilakukan pada lapisan luar terpisah dari lapisan dalam
  yang dipakai memilih hyperparameter.

### 2.8 Metrik Regresi

- MAE adalah rata-rata error absolut dalam satuan target. MAE mudah
  ditafsirkan dan tidak terlalu peka terhadap satu error ekstrem.
- RMSE adalah akar rata-rata error kuadrat. Error besar dihukum lebih
  berat, sehingga RMSE berguna mendeteksi kesalahan prediksi ekstrem.
- R² adalah proporsi variasi data yang dijelaskan model terhadap keragaman
  total di sekitar rata-rata target. Nilai dapat negatif bila model lebih
  buruk daripada prediksi rata-rata.
- Mean fold MAE dan pooled out-of-fold MAE adalah dua agregasi berbeda:
  yang pertama merata-ratakan MAE tiap fold, yang kedua menghitung MAE
  dari seluruh prediksi out-of-fold gabungan. Label metrik harus konsisten
  antara Bab 4 dan tabel hasil.
- Seleksi model berdasarkan satu metrik, dengan metrik lain sebagai
  pendamping, perlu justifikasi tertulis terutama untuk pembaca sipil.

### 2.9 Tuning Hyperparameter

- Hyperparameter adalah pengaturan sebelum pelatihan, berbeda dari
  parameter yang dipelajari model dari data.
- Random search mengambil kandidat combination secara acak dari ruang
  pencarian. Dibandingkan grid search, random search lebih efisien ketika
  hanya sebagian hyperparameter yang paling berpengaruh.
- Keterbatasan random search adalah jumlah kandidat yang terbatas dan
  risiko pemilihan yang menyesuaikan diri pada fold evaluasi tuning.

### 2.10 SHAP

- SHAP (SHapley Additive exPlanations) menguraikan satu prediksi menjadi
  kontribusi setiap fitur berdasarkan nilai Shapley dari teori permainan
  kooperatif.
- Sifat aditif: baseline ditambah jumlah seluruh nilai SHAP per baris sama
  dengan prediksi model untuk baris tersebut.
- TreeExplainer menghitung nilai SHAP secara eksak untuk model berbasis
  pohon. DeepExplainer dipakai untuk jaringan saraf dalam.
- Kepentingan global diukur dengan mean absolute SHAP: rata-rata besar
  mutlak kontribusi satu fitur atas banyak baris. Arah pengaruh dibaca
  dari rata-rata nilai SHAP bertanda.
- SHAP menjelaskan model, bukan sebab fisik. Fitur yang berkorelasi saling
  berbagi kontribusi, sehingga peringkat SHAP harus dibahas bersama
  struktur data, khususnya fitur agregat yang merupakan penjumlahan kolom
  mentah.

### 2.11 Posisi Penelitian terhadap Studi Terdahulu

- Daftar referensi pendukung pada Bab 2 memuat studi penerapan PCI,
  Bina Marga, dan SDI pada ruas jalan tertentu di berbagai wilayah
  Indonesia.
- Kebaruan proyek ini terletak pada tiga hal: prediksi PCI dari kuantitas
  kerusakan dengan machine learning, validasi berulang per ruas jalan, dan
  interpretasi SHAP untuk model terpilih.
- Argumen kebaruan harus dirumuskan sebagai posisi metodologis, bukan
  klaim bahwa topik PCI sendiri adalah baru.

## 3. Bahan untuk Bab 4: Analisis dan Pembahasan

### 3.1 Karakteristik Data dan Pembagian

- Dataset memuat 1.177 segmen dari 34 ruas dengan PCI rata-rata 65.28.
- Distribusi kategori: Good 285, Satisfactory 253, Fair 242, Poor 215,
  Very Poor 110, Serious 41, dan Failed 31 segmen.
- Sebanyak 146 segmen (12,4%) memiliki PCI tepat 100 dan 22 segmen
  memiliki PCI 0. Penumpukan pada nilai 100 disebut plateau PCI = 100.
- Fitur model berjumlah 59: 55 kolom kerusakan mentah yang diubah menjadi
  density, ditambah 4 fitur agregat.
- Pembagian terpilih memakai seed 39: 939 segmen latih dari 27 ruas dan
  238 segmen uji dari 7 ruas, memenuhi ketiga kriteria pada bagian 2.7
  versi penerapan di pipeline.

### 3.2 Hasil Tuning

| Model | Parameter terpilih | Skor tuning terbaik |
|---|---|---|
| RF | n_estimators 300, max_depth 20, min_samples_split 2, min_samples_leaf 1, max_features 0.4, max_samples 0.7 | 5.926 |
| XGBoost | n_estimators 300, max_depth 5, learning_rate 0.1, subsample 0.6, colsample_bytree 0.7, min_child_weight 3, gamma 0.3, reg_lambda 3 | 4.495 |
| ANN | hidden_layers (128, 64), activation relu, dropout 0.0, learning_rate 0.003, weight_decay 0.0, batch_size 64 | 4.444 |

ANN mencatat skor tuning terbaik, tetapi hasil repeated cross-validation
menunjukkan ANN bukan model terbaik. Perbedaan ini adalah bahan
pembahasan penting: skor tuning hanya berasal dari satu repeat pembagian,
sedangkan kesimpulan akhir memakai 10 repeat.

### 3.3 Perbandingan Performa Cross-Validation

| Model | CV MAE mean ± SD | CI95 MAE | CV RMSE mean | CV R² mean | Menang | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 4.399 ± 0.179 | 4.288 sampai 4.510 | 7.339 | 0.907 | 9/10 | 2.905 | 4.909 | 0.960 |
| ANN | 5.084 ± 0.411 | 4.829 sampai 5.339 | 8.633 | 0.871 | 1/10 | 3.105 | 4.997 | 0.959 |
| RF | 5.941 ± 0.124 | 5.865 sampai 6.018 | 9.120 | 0.856 | 0/10 | 3.952 | 6.212 | 0.937 |

- Rentang MAE per repeat: XGBoost 4.128 sampai 4.778, ANN 4.474 sampai
  5.819, RF 5.809 sampai 6.174.
- Interval kepercayaan XGBoost tidak tumpang tindih dengan kedua model
  lain, sedangkan interval ANN dan RF juga terpisah satu sama lain.
- Pembahasan dalam naskah perlu membedakan tiga hal yang berbeda:
  besar error absolut, konsistensi antar repeat, dan kinerja pada data uji.

### 3.4 Pola Error per Bin PCI

Rata-rata MAE per bin PCI menunjukkan error terbesar selalu pada bin
terendah, yaitu 0-20: RF 19.30, XGBoost 13.01, ANN 11.92. Error menurun
seiring naiknya bin PCI pada ketiga model. Pada bin tepat 100, RF dan
XGBoost hampir sempurna dengan MAE 0.09, sedangkan ANN tertinggal pada
3.28. Pola ini mendukung dua argumen pembahasan:

- Segmen ber-PCI rendah adalah yang paling sulit diprediksi karena
  jumlahnya sedikit dan ragam kerusakannya besar.
- ANN cenderung menarik prediksi menjauhi nilai ekstrem 100, sehingga
  segmen sempurna tanpa kerusakan justru menjadi sumber error khas ANN.

### 3.5 Penerapan Aturan 1-SE

- Rata-rata MAE terendah adalah XGBoost sebesar 4.399 dengan standard
  error 0.057, sehingga batas 1-SE berada pada 4.456.
- ANN pada 5.084 dan RF pada 5.941 berada di luar batas, sehingga tidak
  ada model setara dan penyeimbang tidak diperlukan.
- Selisih XGBoost terhadap ANN adalah 0.684 poin PCI, jauh lebih besar
  daripada satu standard error, sehingga pemilihan dinyatakan tegas dalam
  naskah.

### 3.6 Mengapa Metrik Uji Lebih Baik daripada Cross-Validation

- Ketiga model memiliki Test MAE lebih rendah daripada CV MAE.
- Penjelasan yang didukung data meliputi komposisi data uji yang hanya 7
  ruas dan cenderung lebih mudah bagi model tree, serta variabilitas
  pemilihan akibat jumlah ruas uji yang kecil.
- Perbedaan ini bukan bukti kebocoran data. Angka ketiga model berasal
  dari artefak yang sama dan pembagian uji telah terpisah sejak awal. Kalimat pembahasan yang aman berbunyi: metrik uji dibaca sebagai
  evaluasi akhir pada ruas yang ditahan, bukan sebagai ukuran umum
  kinerja jaringan jalan.

### 3.7 Pembahasan Perbandingan Algoritme

- XGBoost unggul karena boosting memperbaiki error secara berurutan dan
  regularisasinya menahan ledakan kompleksitas pada data tabular kecil.
- ANN berada di tengah: mampu menangkap interaksi nonlinier, tetapi
  variabilitas antar repeat terbesar dan lemah pada plateau PCI = 100.
- RF paling stabil dalam arti sebaran antar repeat kecil, tetapi biasnya
  lebih tinggi karena pengrata-rataan banyak pohon melemahkan tangkapan
  error ekstrem.
- Urutan ini adalah interpretasi atas hasil satu dataset, bukan hukum
  umum. Naskah perlu menyatakan ketergantungan kesimpulan pada karakteristik
  data tabular berukuran kecil sampai sedang.

### 3.8 Pembahasan SHAP

- Urutan jenis kerusakan teratas: GATOR_CRACK 4.350 (50,8%, negatif),
  POTHOLES 2.546 (29,8%, negatif), RUTTING 0.466 (5,4%, negatif),
  LT_CRACK 0.418 (4,9%, positif), PATCHING 0.278 (3,3%, negatif).
- Dua jenis pertama menyumbang 80,6% kontribusi per jenis. Dominasi gator
  crack dibahas sebagai sinyal kegagalan kelelahan struktur, sedangkan
  potholes dibahas sebagai kerusakan lanjut permukaan.
- Arah positif pada LT_CRACK tidak boleh dibaca sebagai retak yang
  memperbaiki jalan. Arah SHAP adalah asosiasi di dalam model pada data
  ini, dan dapat timbul dari korelasi dengan jenis kerusakan lain.
- TOTAL_DENSITY ber-mean absolute SHAP 11.131 (40,7% dari seluruh fitur).
  Karena fitur agregat adalah penjumlahan kolom mentah, kontribusi tidak
  dijumlahkan dengan kontribusi jenis kerusakan mentah.
- Baseline 100.20 menjelaskan bahwa model tidak dibatasi pada skala
  maksimum 100 saat memprediksi segmen tanpa kerusakan.

## 4. Bahan untuk Bab 5: Kesimpulan dan Saran

### 4.1 Kesimpulan yang Didukung Data

1. XGBoost adalah model terpilih dengan CV MAE 4.399 ± 0.179 dan
   memenangkan 9 dari 10 repeat.
2. Validasi per ruas jalan dengan 10 repeat menghilangkan leakage antar
   segmen satu ruas dan memberi ukuran ketidakpastian kinerja.
3. GATOR_CRACK dan POTHOLES adalah jenis kerusakan dengan kontribusi
   SHAP terbesar, dan fitur agregat TOTAL_DENSITY juga berpengaruh besar
   sebagai ringkasan beban kerusakan keseluruhan.
4. Error terpusat pada segmen PCI rendah, sedangkan segmen tanpa
   kerusakan diprediksi sangat akurat oleh model tree.
5. Data uji menghasilkan metrik yang lebih baik daripada cross-validation,
   dengan catatan komposisi 7 ruas uji yang terbatas.

### 4.2 Keterbatasan Penelitian

- Keterbatasan data: 34 ruas secara keseluruhan dan 7 ruas uji; satu
  wilayah dan satu periode survei; distribusi PCI tidak seimbang dengan
  plateau pada 100 dan sedikit segmen PCI rendah.
- Keterbatasan inferensi: tuning hanya 20 kandidat pada satu repeat;
  tidak ada nested cross-validation; tidak ada interval ketidakpastian
  per prediksi.
- Keterbatasan model: ANN bervariasi antar repeat dan lemah di plateau;
  SHAP tidak membuktikan sebab fisik; fitur agregat berkolinearitas
  dengan fitur mentah.
- Keterbatasan terapan: prediksi mewarisi error survei asal dan error
  regresi, sehingga tidak menggantikan survei PCI lapangan untuk desain
  penanganan per proyek.

### 4.3 Saran

Pemetaan langsung digunakan untuk merumuskan saran per keterbatasan:

| Keterbatasan | Saran tindak lanjut |
|---|---|
| Ruas sedikit dan satu wilayah | Menambah ruas, wilayah, dan periode survei; menguji model pada data eksternal |
| Plateau PCI = 100 | Memodelkan segmen tanpa kerusakan secara eksplisit, misalnya model dua tahap |
| Tuning satu repeat | Memakai nested cross-validation atau memperluas kandidat tuning |
| Tanpa ketidakpastian prediksi | Menyertakan interval prediksi per segmen untuk keputusan prioritas |
| SHAP berkorelasi | Memvalidasi temuan SHAP dengan survei lapangan dan analisis per ruas |
| Error besar pada PCI rendah | Menambah contoh kerusakan berat dan melaporkan error per bin PCI sebagai metrik wajib |

## 5. Rumus Inti yang Perlu Muncul dalam Naskah

Rumus berikut cukup dikutip sekali pada Bab 2 dan dipakai kembali pada
Bab 4 tanpa pengulangan penurunan rumus (detail perhitungan PCI per
segmen mengikuti dokumen dataset proyek):

    density = kuantitas kerusakan / SEGMENT_AREA
    m = 1 + (9/98) x (100 - HDV), dibatasi maksimum 10
    TDV = jumlah DV terbesar sebanyak floor(m) + DV berikutnya x fraksi m
    PCI = 100 - CDV maksimum
    MAE = rata-rata dari |nilai aktual - nilai prediksi|
    RMSE = akar dari rata-rata dari (nilai aktual - nilai prediksi)^2
    R² = 1 - (jumlah error kuadrat / jumlah deviasi kuadrat dari rata-rata)
    SE = standar deviasi antar repeat / akar banyaknya repeat
    CI95 = mean ± 1,96 x SE

## 6. Catatan Konsistensi Angka Antar Bab

Angka berikut dipakai apa adanya di ketiga bab agar tidak terjadi
pertentangan:

- 1.177 segmen, 34 ruas, 59 fitur (55 mentah + 4 agregat).
- Pembagian 939 latih dan 238 uji, seed split 39, ruas latih 27 dan ruas
  uji 7.
- Cross-validation 5 fold x 10 repeat, seed CV 42, model terpilih XGBoost.
- CV MAE XGBoost 4.399 ± 0.179, interval kepercayaan 4.288 sampai 4.510,
  test MAE 2.905, test RMSE 4.909, dan test R² 0.960.
- Dua jenis kerusakan teratas SHAP adalah GATOR_CRACK dan POTHOLES.
- Angka usang pada draf naskah yang tidak dipakai di mana pun:
  32 ruas, 1.129 segmen, dan pemilihan model berdasarkan RMSE data uji.
