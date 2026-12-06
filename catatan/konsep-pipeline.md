# Konsep Pipeline PCI-ML: Validasi, Model, SHAP, dan Keterbatasan

Catatan ini merangkum konsep yang diperlukan untuk memahami dan
mempresentasikan pipeline. Isi dibagi menjadi empat bagian: dasar
cross-validation, model dan tuning, SHAP dan pembacaan hasil, serta
keterbatasan dan pengembangan lanjutan.

## 1. Cross-Validation dan Metrik

- Leakage: kebocoran informasi dari data uji ke pelatihan. Pembagian per
  baris segmen menimbulkan leakage karena segmen dalam satu ruas yang sama
  terbagi di kedua sisi.
- Group split: pembagian dilakukan per ruas jalan (ROAD_ID). Seluruh
  segmen satu ruas selalu berada di satu sisi, yaitu latih atau uji.
- Fold dan repeat: data latih dibagi menjadi 5 fold untuk pengujian
  bergantian. Pembagian diulang 10 kali (repeat) dengan susunan berbeda
  agar kinerja tidak bergantung pada satu pembagian kebetulan.
- Stratified: proporsi bin PCI (0-20, 20-40, 40-60, 60-80, 80-100, dan 100)
  dijaga seimbang antar fold. Pembagian fold memakai pencarian lokal
  ter-seed yang menyeimbangkan ukuran fold dan sebaran bin PCI.
- Out-of-fold: prediksi untuk satu baris dibuat oleh model yang tidak
  pernah dilatih memakai baris tersebut. Setiap baris memiliki satu
  prediksi out-of-fold per repeat.
- Data uji: 238 segmen dari 7 ruas yang tidak dipakai pada tahap mana pun
  sebelumnya. Data uji hanya dipakai satu kali sebagai evaluasi akhir dan
  tidak ikut memilih model.
- Mean, standar deviasi, dan standard error: mean MAE dari 10 repeat adalah
  angka kinerja utama; standar deviasi menunjukkan variasi antar repeat;
  standard error adalah standar deviasi dibagi akar 10 dan menjadi dasar
  aturan 1-SE.
- MAE (mean absolute error): rata-rata besar error dalam poin PCI.
  Satuan sama dengan PCI sehingga mudah ditafsirkan.
- RMSE (root mean squared error): akar rata-rata error kuadrat. Error
  besar dihukum lebih berat daripada MAE.
- R²: proporsi variasi nilai aktual yang dijelaskan model. Nilai 1 berarti
  sempurna, 0 berarti tidak lebih baik daripada prediksi rata-rata, dan
  nilai negatif berarti lebih buruk daripada rata-rata.

## 2. Model dan Tuning

Tugas proyek ini adalah regresi tabular: satu baris adalah satu segmen
jalan, kolomnya fitur numerik, dan targetnya satu nilai PCI. Tiga model
dibandingkan dengan data dan kriteria yang sama.

- Random Forest (RF): banyak decision tree dibangun secara paralel, tiap
  pohon dari sampel bootstrap dan sebagian fitur per node. Prediksi akhir
  adalah rata-rata semua pohon. RF tidak memerlukan standardisasi.
- XGBoost: pohon dibangun secara berurutan, tiap pohon memperbaiki error
  gabungan pohon sebelumnya. Learning rate memperkecil kontribusi tiap
  pohon baru. Parameter pengendali utama adalah max_depth, gamma,
  min_child_weight, reg_lambda, subsample, dan colsample_bytree.
- ANN: jaringan dengan lapisan tersembunyi, fungsi aktivasi (relu atau
  tanh), dan dropout untuk mengurangi overfitting. Fitur dan target
  distandardisasi. Pelatihan memakai optimizer Adam dan early stopping:
  pelatihan berhenti bila error validasi berhenti membaik, lalu bobot
  terbaik dipakai.
- Standardisasi ANN: rata-rata dan standar deviasi fitur latih disimpan di
  dalam model. Prediksi jaringan dikembalikan dari skala terstandardisasi
  ke skala PCI asli.
- Early stopping ANN: pada fold cross-validation, data validasi dipilih
  per ruas jalan. Pada final fit, data validasi dipilih acak per baris.
- Fitur density: kuantitas kerusakan dibagi SEGMENT_AREA agar segmen
  berlainan luas dapat dibandingkan secara adil. Hasil dibatasi 0 sampai 1.
- Fitur agregat: TOTAL_DENSITY, TOTAL_L, TOTAL_M, dan TOTAL_H adalah total
  kerusakan dan total per tingkat keparahan. Fitur ini membantu model
  membaca beban kerusakan keseluruhan, tetapi berkolinearitas dengan kolom
  mentah karena merupakan penjumlahan kolom tersebut.
- Hyperparameter: pengaturan model yang ditentukan sebelum pelatihan,
  misalnya max_depth pada RF dan learning_rate pada XGBoost.
- Tuning: random search memakai ParameterSampler dengan seed tetap.
  Sebanyak 20 kandidat per model dievaluasi pada fold pertama, dan yang
  dipilih adalah kandidat dengan rata-rata MAE per fold terendah.
- Aturan 1-SE: model dengan rata-rata MAE terendah adalah kandidat awal.
  Model lain dalam satu standard error dianggap setara. Di antara yang
  setara, pemenang dipilih dari RMSE rata-rata terendah, lalu jumlah repeat
  terbanyak yang dimenangkan. Pada proyek ini XGBoost memenangkan 9 dari
  10 repeat, sehingga penyeimbang tidak diperlukan.

## 3. SHAP dan Pembacaan Hasil

- SHAP: metode yang menguraikan satu prediksi menjadi kontribusi tiap
  fitur. Untuk model tree berlaku sifat aditif: baseline ditambah jumlah
  seluruh nilai SHAP sama dengan prediksi model.
- Baseline: prediksi untuk segmen dengan semua fitur kerusakan nol. Pada
  XGBoost terpilih baseline bernilai 100.20 poin PCI. Nilai sedikit di
  atas 100 muncul karena XGBoost tidak memotong keluarannya pada batas
  skala PCI.
- Mean absolute SHAP: rata-rata besar mutlak kontribusi satu fitur pada
  seluruh segmen uji. Nilai ini adalah ukuran kepentingan global.
- Arah: rata-rata SHAP bertanda menentukan arah. Arah negatif berarti
  keberadaan kerusakan cenderung menurunkan prediksi PCI.
- Temuan jenis kerusakan: GATOR_CRACK paling dominan dengan kontribusi
  50,8% dan arah negatif, diikuti POTHOLES sebesar 29,8%. Jenis berikutnya
  masing-masing hanya 3% sampai 5%. Dominasi gator crack masuk akal secara
  fisik karena retak kulit buaya umumnya menandakan kegagalan kelelahan
  struktur perkerasan.
- Fitur agregat: TOTAL_DENSITY memiliki mean absolute SHAP terbesar,
  yaitu 11.131. Kontribusi fitur agregat tidak boleh dijumlahkan secara
  harfiah ke kontribusi jenis kerusakan mentah karena keduanya adalah
  penguraian yang sama atas prediksi yang sama.
- Batasan SHAP: SHAP menjelaskan perilaku model, bukan sebab fisik.
  Fitur yang saling berkorelasi berbagi kontribusi, dan arah agregat
  dapat menyembunyikan variasi arah antar segmen.
- Kelemahan hasil: error paling besar terjadi pada segmen PCI rendah yang
  jumlahnya lebih sedikit dan kerusakannya lebih beragam. Metrik data uji
  lebih baik daripada cross-validation sebagian karena data uji hanya
  memuat 7 ruas dengan komposisi yang cenderung lebih mudah.

## 4. Keterbatasan dan Pengembangan Lanjutan

- Keterbatasan data: hanya 34 ruas secara keseluruhan dan 7 ruas pada data
  uji. Generalisasi ke wilayah atau periode survei lain belum teruji.
- Ketidakseimbangan distribusi: segmen PCI tinggi mendominasi dan segmen
  PCI rendah sedikit, sehingga model lebih akurat pada rentang PCI tinggi.
- Plateau PCI = 100: banyak segmen tanpa kerusakan menumpuk tepat pada
  nilai 100. Model dua tahap dapat dipertimbangkan untuk memisahkan
  segmen tanpa kerusakan dari segmen lainnya.
- Tuning terbatas: hanya 20 kandidat pada satu fold. Nested
  cross-validation memberi estimasi yang lebih jujur untuk prosedur tuning
  secara keseluruhan.
- Tanpa ketidakpastian per prediksi: keluaran berupa satu nilai PCI tanpa
  rentang kemungkinan untuk segmen tersebut.
- Penerapan praktis: prediksi hanya layak sebagai alat penyaringan dan
  prioritas kunjungan lapangan. Keputusan penanganan per proyek tetap
  memerlukan survei PCI langsung sesuai ASTM D6433.
- Pengembangan yang masuk akal: menambah ruas dan wilayah studi, menguji
  model pada periode survei berbeda, mencoba ensemble dan kalibrasi,
  melaporkan error per bin PCI dan per ruas sebagai metrik pendamping,
  serta menyertakan interval ketidakpastian pada prediksi.
