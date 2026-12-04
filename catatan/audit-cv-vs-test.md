# Audit CV vs Test — `pci-ml-26`

**Tanggal audit:** 3 Desember 2026  
**Objek:** pipeline prediksi PCI di `pci-ml-26.ipynb` dan artefak split `n100_t0.2_s0.01_p0`  
**Dataset kanonis:** `datasets/pci-ml-26.xlsx`  
**Status:** audit selesai, belum ada perubahan kode/model

---

## Ringkasan eksekutif

Pipeline memilih **ANN** sebagai model terbaik berdasarkan CV (MAE 4,314), tetapi pada test **XGBoost** jauh lebih baik (MAE 2,926 vs ANN 4,800). Inversi ini **bukan kebocoran data** dan **bukan kesalahan split**: train/test dipisah per `ROAD_ID`, tidak ada jalan yang overlap, dan tidak ada fitur yang hanya muncul di test.

Penyebab utamanya dua hal yang saling memperkuat:

1. **Test kebetulan didominasi jalan dengan kondisi baik.** Lima dari tujuh jalan test memiliki rata-rata PCI ≥ 74,9 dan menyumbang 75,6% baris test. Sebanyak 26,9% baris test bernilai PCI = 100, dibanding 8,7% di train. Bagi RF/XGB, komposisi ini membuat test terasa "lebih mudah" daripada CV.
2. **ANN sistematis gagal di plafon PCI = 100.** Pada baris dengan PCI aktual 100, MAE OOF ANN = 5,68 (bias −5,68) dan MAE test = 4,74, sedangkan RF/XGB hanya ~0,1–0,2. Prediksi maksimum ANN di test hanya 95,47. Karena test punya 64 baris PCI = 100, kegagalan di satu titik ini menyumbang sekitar **1,21 dari 1,87 selisih MAE XGB−ANN** (≈65%).

Jadi:

- **CV tidak "salah"** — pada OOF, ANN memang lebih akurat di hampir semua bin PCI kecuali 100.
- **Test tidak "aneh"** — ia hanya memberi bobot jauh lebih besar pada titik tempat ANN paling lemah.
- **Selisih ANN−XGB di CV tidak signifikan** (selisih agregat 0,168; rata-rata per fold 0,166; paired t-test p = 0,594), sehingga pemilihan ANN atas XGB sebenarnya berada dalam noise.

Rekomendasi utama: jangan mengklaim ANN sebagai model final hanya dari satu split 7 jalan; gunakan **XGBoost sebagai single model default** saat ini, perbaiki plateau ANN sebelum mempertimbangkannya kembali, dan laporkan ketidakpastian (repeated group splits + cluster bootstrap per jalan).

---

## 1. Ruang lingkup dan artefak yang diaudit

| Komponen | Lokasi |
|---|---|
| Notebook pipeline | `pci-ml-26.ipynb` |
| Dataset mentah | `datasets/pci-ml-26.xlsx` |
| Split aktif | `datasets/pci-ml-26/n100_t0.2_s0.01_p0/` |
| Model & metrik CV | `models/pci-ml-26_n100_t0.2_s0.01_p0/` |
| Prediksi test | `outputs/pci-ml-26_n100_t0.2_s0.01_p0/predictions/` |
| SHAP | `outputs/pci-ml-26_n100_t0.2_s0.01_p0/shap/` |

Split yang diaudit: `n100_t0.2_s0.01_p0`, yaitu pencarian maksimum 100 seed, `test_size=0.2`, toleransi share 1%, `pci_min=0`, dan **seed valid pertama = 39**.

---

## 2. Audit data dan split

### 2.1 Data mentah

| Item | Nilai |
|---|---:|
| Baris | 1.177 |
| Jalan (`ROAD_ID`) | 34 |
| Kolom | 60 |
| Fitur model | 59 (55 fitur distress mentah + 4 agregat `TOTAL_*`) |
| PCI mean / std | 65,28 / 24,64 |
| PCI = 0 | 22 baris |
| PCI = 100 | 146 baris |
| Missing value | 0 |
| Nilai negatif | 0 |
| Duplikat `ROAD_ID` + `SEGMENT_ID` | 0 |
| Segmen per jalan | min 4, median 40, maks 85 |

Data bersih secara teknis. Tidak ada duplikat fitur dengan label PCI yang bertentangan.

### 2.2 Split train/test

| Item | Train | Test |
|---|---:|---:|
| Baris | 939 | 238 |
| Jalan | 27 | 7 |
| PCI mean | 62,89 | 74,68 |
| PCI std | 24,05 | 24,73 |
| PCI = 100 | 8,7% | 26,9% |
| Kategori "Good" (PCI > 85) | 19,7% | 42,0% |
| Kategori "Failed" (PCI ≤ 10) | 2,9% | 1,7% |

`gap` di `meta.json` = **12,4569**, didefinisikan sebagai:

```text
gap = |mean_train − mean_test| + |std_train − std_test|
    = 11,7839 + 0,6730
    = 12,4569
```

`gap` hanya deskriptif; ia **tidak** dipakai untuk memilih seed. Kode memilih seed valid pertama yang lolos tiga kriteria: share test 20% ± 1%, tidak ada fitur yang hanya muncul di test, dan test punya minimal satu baris PCI = 0. Artinya komposisi test adalah hasil undian acak yang dibatasi, bukan split yang diseimbangkan.

### 2.3 Komposisi jalan test

| Jalan | n | Mean PCI | Std | % PCI=100 |
|---|---:|---:|---:|---:|
| R002 | 40 | 53,52 | 9,86 | 0% |
| R003 | 18 | 39,14 | 21,64 | 0% |
| R019 | 40 | 74,91 | 18,09 | 15% |
| R020 | 40 | 88,33 | 21,61 | 52% |
| R026 | 60 | 83,22 | 25,77 | 43% |
| R030 | 20 | 86,30 | 13,53 | 30% |
| R032 | 20 | 83,97 | 11,72 | 25% |

**5 dari 7 jalan** memiliki mean PCI ≥ 74,9. Kelima jalan itu menyumbang **180 dari 238 baris (75,6%)**. Hanya R003 yang benar-benar buruk; R002 masih tergolong "Poor" (53,5).

Ini bukan pelanggaran prosedur, tetapi menjelaskan mengapa angka test tidak bisa dibandingkan langsung dengan CV yang mencakup 27 jalan dengan komposisi lebih berat ke kondisi menengah/buruk.

### 2.4 Plateau PCI = 100 dan baris tanpa distress

| Item | Nilai |
|---|---:|
| Baris dengan semua fitur distress mentah = 0 | 136 |
| Di train | 79 |
| Di test | 57 (24,0% dari test) |
| PCI baris-baris tersebut | **selalu tepat 100** |

Fakta ini penting: 57 dari 64 baris PCI = 100 di test adalah baris **tanpa distress sama sekali**. Model yang memahami domain seharusnya memprediksi 100 untuk baris seperti ini. RF/XGB hampir sempurna; ANN tidak.

---

## 3. Metrik CV vs test

Metrik dihitung ulang dari prediksi OOF dan prediksi test yang tersimpan. Hasilnya identik dengan artefak (selisih pembulatan).

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Test − CV MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF | 5,7068 | 8,6453 | 0,8707 | 3,8408 | 6,0735 | 0,9394 | **−1,866** |
| XGB | 4,4822 | 7,3794 | 0,9058 | 2,9259 | 4,8320 | 0,9617 | **−1,556** |
| ANN | 4,3141 | 6,8740 | 0,9182 | 4,8002 | 6,0521 | 0,9398 | **+0,486** |

Negatif = test lebih baik daripada CV.

Bias prediksi (mean `predicted − actual`):

| Model | Bias CV | Bias test |
|---|---:|---:|
| RF | +0,671 | +0,500 |
| XGB | −0,188 | −0,083 |
| ANN | −0,605 | **−0,706** |

### 3.1 Peringkat

| Peringkat | CV | Test |
|---|---|---|
| 1 | ANN (4,314) | XGB (2,926) |
| 2 | XGB (4,482) | RF (3,841) |
| 3 | RF (5,707) | ANN (4,800) |

Terjadi **inversi penuh**: model yang menang di CV justru kalah di test, dan sebaliknya.

### 3.2 Apakah perbedaan CV signifikan?

| Pasangan | Selisih MAE per fold | Paired t-test | Wilcoxon |
|---|---:|---:|---:|
| ANN − XGB | −0,166 | p = 0,594 | p = 0,812 |
| ANN − RF | −1,394 | p = 0,013 | p = 0,062 |
| XGB − RF | −1,228 | p = 0,004 | p = 0,062 |

Dengan hanya 5 fold, **ANN dan XGB tidak dapat dibedakan secara statistik**. Pipeline memilih ANN karena MAE dan RMSE CV-nya paling rendah, tetapi XGB masih berada di dalam band 1-SE ANN:

| Model | MAE CV | SE fold | Band 1-SE |
|---|---:|---:|---:|
| ANN | 4,3141 | 0,4529 | 4,7669 |
| XGB | 4,4822 | 0,6744 | 5,1567 |
| RF | 5,7068 | 0,6629 | 6,3697 |

Jadi premis "CV memilih ANN dengan yakin" tidak kuat. Yang benar: **CV memilih ANN dengan selisih yang berada dalam noise, lalu test memperlihatkan konsekuensi dari kelemahan ANN di plateau.**

---

## 4. Akar masalah

### 4.1 Distribusi test lebih mudah untuk model tree

Test memiliki jauh lebih banyak baris kondisi baik:

| Kategori | Train | Test |
|---|---:|---:|
| Good (PCI > 85) | 19,7% | **42,0%** |
| Satisfactory (70–85) | 22,5% | 17,6% |
| Fair (55–70) | 21,7% | 16,0% |
| Poor (40–55) | 18,8% | 16,0% |
| Very Poor (25–40) | 10,8% | 3,8% |
| Serious (10–25) | 3,6% | 2,9% |
| Failed (≤10) | 2,9% | 1,7% |

Distribusi PCI per bin:

| Bin PCI | Train | Test |
|---|---:|---:|
| 0–20 | 4,5% | 4,2% |
| 20–40 | 12,8% | 4,2% |
| 40–60 | 26,0% | 21,8% |
| 60–80 | 31,3% | 21,8% |
| 80–100 | 16,7% | 21,0% |
| **100** | **8,7%** | **26,9%** |

Untuk menguji seberapa besar efek komposisi, prediksi test diberi bobot ulang agar distribusi bin PCI-nya sama dengan train:

| Model | Test MAE asli | Test MAE terbobot | Perubahan |
|---|---:|---:|---:|
| RF | 3,8408 | 4,7445 | +0,904 |
| XGB | 2,9259 | 3,5899 | +0,664 |
| ANN | 4,8002 | 4,8655 | +0,065 |

Kesimpulan:

- **RF** paling diuntungkan komposisi test. Setelah bobot disamakan, RF memburuk 0,90 dan tidak lagi kompetitif.
- **XGB** tetap model terbaik setelah reweighting (3,590), unggul 1,28 dari ANN.
- **ANN** hampir tidak terpengaruh reweighting karena errornya tersebar, bukan hanya soal komposisi.

### 4.2 ANN gagal di plafon PCI = 100

Ini penyebab utama inversi. Error per bin PCI aktual (OOF, 5-fold GroupKFold pada train):

| Bin PCI | RF | XGB | ANN |
|---|---:|---:|---:|
| 0–20 | 17,462 | 11,993 | **9,637** |
| 20–40 | 7,440 | 5,993 | **4,936** |
| 40–60 | 5,649 | 4,969 | **4,417** |
| 60–80 | 5,182 | 4,072 | **3,844** |
| 80–100 | 5,234 | 3,616 | **2,423** |
| **100** | **0,110** | **0,106** | **5,680** |

ANN lebih baik dari XGB di **semua bin kecuali tepat di 100**. Di titik itu ANN runtuh.

Detail plateau:

| Model | MAE OOF @ PCI=100 | Bias OOF @ PCI=100 | MAE test @ PCI=100 | Prediksi maks test |
|---|---:|---:|---:|---:|
| RF | 0,110 | −0,110 | 0,215 | 100,00 |
| XGB | 0,106 | 0,000 | 0,245 | 100,29 |
| ANN | **5,680** | **−5,680** | **4,737** | **95,47** |

Prediksi maksimum ANN di OOF = 97,50 dan di test = 95,47; persentil 99 OOF = 94,70. ANN **tidak pernah** mencapai 100.

Kontribusi ke selisih test XGB−ANN:

```text
Selisih MAE total = 4,8002 − 2,9259 = 1,8743
Kontribusi bin PCI=100 = (4,737 − 0,245) × 64/238 = 1,2084
Porsi = 1,2084 / 1,8743 ≈ 64,5%
```

Jadi hampir dua pertiga keunggulan XGB di test berasal dari satu perilaku: **menangani plafon 100**.

Bukti tambahan dari SHAP: baseline "semua fitur distress = 0" menghasilkan prediksi PCI **95,30** untuk ANN, sedangkan XGB **99,94**. Bahkan pada input tanpa distress, ANN tidak sampai 100.

> Artefak SHAP ANN dihapus saat cleanup 4 Desember 2026 (model terpilih protokol aktif adalah XGB). Angkanya tetap dapat diverifikasi dari riwayat git: `git checkout 5f3c74c -- outputs/pci-ml-26_n100_t0.2_s0.01_p0/shap/`.

### 4.3 Variansi test hanya 7 jalan dan selection noise

Test terdiri dari 7 jalan. Satu jalan bisa menggeser MAE agregat cukup besar. Untuk mengukur ketidakpastian, error di-bootstrap pada level jalan (cluster bootstrap):

| Perbandingan | Selisih rata-rata per jalan | 95% CI | Jalan yang lebih baik |
|---|---:|---|---:|
| XGB − ANN | −1,727 | [−2,519; −0,888] | XGB menang 6/7 |
| XGB − RF | −0,837 | [−1,482; −0,243] | XGB menang 6/7 |
| RF − ANN | −0,890 | [−2,165; +0,365] | RF menang 4/7, tidak signifikan |

Metode: 10.000 resampel jalan dengan penggantian, setiap jalan diberi bobot sama (bukan bobot per baris). Jika yang di-bootstrap adalah MAE baris gabungan, hasilnya mirip: XGB−ANN ≈ −1,85 [−2,59; −1,01].

MAE per jalan pada test:

| Jalan | RF | XGB | ANN |
|---|---:|---:|---:|
| R002 | 4,74 | 2,81 | 3,81 |
| R003 | 6,90 | 6,62 | 6,40 |
| R019 | 6,32 | 4,13 | 5,08 |
| R020 | 2,48 | 1,94 | 4,23 |
| R026 | 2,51 | 2,31 | 5,29 |
| R030 | 2,42 | 1,45 | 3,41 |
| R032 | 2,46 | 2,71 | 5,85 |

XGB mengalahkan ANN di 6 dari 7 jalan; satu-satunya kekalahan XGB adalah R003, jalan terburuk di test.

Selain itu, 20 split acak berbasis jalan (parameter model tetap) memberikan:

| Model | Menang di |
|---|---:|
| XGB | 11/20 |
| ANN | 9/20 |
| RF | 0/20 |

XGB tidak mendominasi secara mutlak, tetapi **RF tidak pernah menang**, dan XGB adalah pilihan paling stabil. MAE test juga sangat berkorelasi dengan mean PCI test:

| Model | Korelasi MAE test vs mean PCI test |
|---|---:|
| RF | −0,87 |
| XGB | −0,77 |
| ANN | −0,51 |

Artinya: semakin tinggi kualitas jalan di test, semakin rendah MAE — terutama untuk RF. Ini menguatkan bahwa angka test sangat bergantung pada komposisi jalan.

### 4.4 Fold CV juga tidak seimbang

| Fold | n | Jalan | Mean PCI | % PCI=100 |
|---|---:|---:|---:|---:|
| 1 | 185 | 4 | 71,75 | 27,6% |
| 2 | 190 | 5 | 53,68 | 3,7% |
| 3 | 188 | 6 | 55,28 | 1,1% |
| 4 | 190 | 6 | 62,80 | 10,5% |
| 5 | 186 | 6 | 71,29 | 1,1% |

Fold 1 sangat berbeda dari fold 2–3. MAE rata-rata 5 fold menyembunyikan variansi ini; karena itu pelaporan harus menyertakan SD/SE per fold, bukan hanya mean.

### 4.5 Early stopping ANN tidak group-aware (kontributor kecil)

`ann.py` memakai split validasi acak **per baris** (10% baris dari data fold), bukan per jalan. Ini secara teknis tidak ideal karena baris dari jalan yang sama bisa muncul di train dan validasi internal.

Namun dampaknya kecil: versi group-aware menghasilkan CV MAE **4,411** vs **4,314** (memburuk ~0,10). Ini bukan penyebab utama, tetapi tetap perlu diperbaiki untuk validitas prosedur.

### 4.6 Ringkasan kontribusi

| Penyebab | Bukti | Dampak |
|---|---|---|
| Komposisi test berat ke jalan baik | 26,9% PCI=100; 5/7 jalan mean ≥74,9; reweighting menaikkan MAE RF +0,90 | Menjelaskan test RF/XGB lebih baik dari CV |
| ANN gagal di PCI=100 | MAE 5,68 OOF / 4,74 test; max pred 95,47 | Menjelaskan ~65% selisih XGB−ANN |
| Selection noise | ANN−XGB CV hanya 0,168 (agregat); p=0,594; repeated split 11 vs 9 | Menjelaskan mengapa "pemenang CV" rapuh |
| Fold CV heterogen | Mean PCI fold 53,7–71,8; %PCI=100 1,1–27,6% | Mean CV perlu SE/CI |
| Early stopping tidak group-aware | 4,314 → 4,411 | Kecil, tetapi perbaiki |

---

## 5. Eksperimen verifikasi

Semua eksperimen memakai hyperparameter tersimpan dan artefak split aktif; tidak ada retuning 100 iterasi.

| # | Eksperimen | Hasil | Interpretasi |
|---|---|---|---|
| 1 | Hitung ulang metrik dari prediksi tersimpan | Cocok dengan artefak | Angka laporan valid |
| 2 | Reload model lalu prediksi ulang test | Max diff 3,8×10⁻⁶ | Model tersimpan konsisten |
| 3 | Reweighting test ke distribusi train | RF 4,745; XGB 3,590; ANN 4,866 | Komposisi menjelaskan RF; XGB tetap terbaik |
| 4 | All-road 5-fold GroupKFold, parameter tetap | RF 5,192; XGB 4,132; ANN 4,092 | ANN unggul tipis secara keseluruhan |
| 5 | Eksperimen #4 dibatasi 7 jalan test | RF 3,899; XGB 3,014; ANN 4,138 | Di stratum jalan test, XGB menang |
| 6 | Override prediksi → 100 untuk baris tanpa distress | ANN OOF 4,314→3,831; test 4,800→3,674 | Plateau ANN bisa diperbaiki signifikan |
| 7 | Ensemble equal-weight | OOF 4,062; test 2,876 | Ensemble mengalahkan single model di OOF |
| 8 | Ensemble XGB+ANN | OOF 3,617; test 2,923 | Hampir setara XGB di test |
| 9 | NNLS / grid weights pada OOF | OOF 3,500 / 3,605; test 2,900 / 3,062 | Bobot optimal cenderung ke XGB+ANN |
| 10 | Isotonic calibration fit OOF | ANN 3,571/3,420; ensemble 3,563/2,262 | Menjanjikan, tetapi harus divalidasi nested |
| 11 | Ensemble + override | OOF 3,902; test 2,507 | Perbaikan besar, perlu uji repeated split |
| 12 | Group-aware early stopping ANN | 4,411 vs 4,314 | Efek kecil |
| 13 | Cluster bootstrap per jalan | XGB−ANN −1,727 [−2,519; −0,888] | Keunggulan XGB di test cukup konsisten |
| 14 | 20 repeated road splits | XGB 11/20; ANN 9/20; RF 0/20 | Tidak ada dominasi mutlak; RF tidak kompetitif |

Catatan penting untuk eksperimen #5: all-road GroupKFold mencakup 34 jalan, sehingga 7 jalan test tetap diprediksi out-of-fold. Ini bukan evaluasi test yang bocor, melainkan estimasi performa pada **tipe jalan** yang sama dengan test.

### 5.1 Mengapa eksperimen #4 dan #5 berbeda?

- #4 mengaverage seluruh 34 jalan. Mayoritas jalan berada di kondisi menengah; ANN unggul di sana.
- #5 hanya melihat 7 jalan test yang didominasi kondisi baik dan 26,9% PCI=100. Di stratum ini ANN kalah karena plateau.

Ini adalah bukti paling langsung bahwa inversi CV→test disebabkan **interaksi komposisi jalan dengan kelemahan ANN di PCI=100**, bukan karena CV "bocor" atau test "tidak valid".

---

## 6. Temuan sekunder

### 6.1 Metrik test tidak dipersistensi

`*_eval.json` hanya menyimpan metrik CV, hyperparameter, dan path prediksi OOF. Metrik test (MAE/RMSE/R²), metrik per jalan, dan metrik per bin **hanya ditampilkan di notebook**. Akibatnya:

- angka test tidak bisa diaudit tanpa membuka notebook,
- laporan bisa berbeda dari artefak jika notebook dijalankan ulang sebagian,
- tidak ada riwayat perbandingan model pada test.

### 6.2 SHAP mengikuti model yang dipilih CV

SHAP dijalankan pada ANN karena ANN yang dipilih CV. Jika model final berubah ke XGB atau ensemble, SHAP harus dijalankan ulang pada model final. SHAP ANN juga memperlihatkan baseline 95,30, konsisten dengan masalah plateau. Pada protokol aktif (repeated stratified group CV) pemenang adalah XGB, sehingga notebook hanya menghitung SHAP untuk XGB; artefak SHAP ANN sudah dibersihkan (lihat catatan di Bagian 4.2).

### 6.3 Dua varian dataset

`pci-ml-rv.xlsx` berbeda dari `pci-ml-26.xlsx`:

- PCI berbeda pada 1.020 dari 1.177 baris,
- selisih mean 3,879 (std 14,17),
- 48 nilai `SEGMENT_AREA` berbeda.

Keduanya tidak boleh dicampur. Audit ini memakai `pci-ml-26.xlsx` sesuai `DATASET` di notebook.

### 6.4 Notebook dan artefak

Metadata eksekusi notebook bertanggal 2026-11-19, sedangkan artefak model 2026-12-03. Notebook juga mengalami perubahan konten di commit `1622de8`. Output notebook yang tersimpan **belum tentu** mencerminkan kode dan artefak terbaru. Perlu eksekusi ulang end-to-end sebelum dipakai sebagai bukti final.

### 6.5 Skema evaluasi dua versi

`save_eval_inputs` menulis `format_version = 1`, lalu `save_cv_outputs` meng-upgrade file yang sama ke `format_version = 2`. Ini tidak salah, tetapi membingungkan konsumen yang membaca JSON di antara dua tahap. Sebaiknya satu skema versioned yang konsisten.

### 6.6 Lingkungan

| Paket | Versi |
|---|---|
| Python | 3.12.16 |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| torch | 2.15.0+cpu |
| shap | 0.54.1 |

Model dapat di-reload dan mereproduksi prediksi tersimpan (selisih maksimum 3,8×10⁻⁶), jadi artefak cukup portabel pada lingkungan ini.

---

## 7. Kesimpulan: mengapa CV dan test berbeda

1. **CV dan test mengukur populasi jalan yang berbeda.** CV mengaverage 27 jalan train dengan 8,7% PCI=100; test berisi 7 jalan dengan 26,9% PCI=100 dan 42% kategori Good.
2. **Pada OOF, ANN sangat baik di hampir semua rentang PCI, kecuali tepat di 100.** Ini adalah kelemahan model, bukan noise acak: bias −5,68 pada 82 baris OOF PCI=100, prediksi maksimum 95,47.
3. **Test memberi porsi besar ke titik kelemahan itu.** 64 baris PCI=100 menyumbang ~65% dari selisih XGB−ANN.
4. **Selisih ANN−XGB di CV tidak signifikan.** Memilih ANN atas XGB adalah keputusan dalam noise; test tidak "membalik" model yang jelas lebih baik, melainkan mengungkap kelemahan yang tidak terlihat di rata-rata CV.
5. **Test hanya 7 jalan.** Angka test sendiri memiliki ketidakpastian lebar; cluster bootstrap dan repeated splits diperlukan sebelum mengklaim satu model unggul.

Dengan kata lain:

> CV menjawab "seberapa baik model pada campuran jalan yang ada di train", sedangkan test menjawab "seberapa baik model pada 7 jalan tertentu yang kebetulan terpilih". Keduanya valid, tetapi menjawab pertanyaan berbeda. Plateau ANN membuat perbedaan pertanyaan itu menjadi perbedaan kesimpulan.

---

## 8. Keterbatasan audit

- Hanya 34 jalan; setiap holdout 20% hanya berisi 6–8 jalan. CI akan lebar.
- Eksperimen repeated split memakai hyperparameter tetap, bukan retuning per split. Ini sengaja agar perubahan berasal dari split, bukan dari tuning.
- Reweighting test adalah analisis sensitivitas, bukan estimasi performa populasi.
- Isotonic calibration dan ensemble diuji pada split aktif; hasilnya belum diverifikasi pada repeated splits.
- Audit tidak mengubah kode, model, atau split. Semua rekomendasi implementasi ada di dokumen terpisah.

---

## 9. Rekomendasi singkat

| Prioritas | Tindakan |
|---|---|
| P0 | Laporkan CV dengan SE/CI dan perlakukan ANN–XGB sebagai tie; jangan pilih model dari selisih 0,17 |
| P0 | Simpan metrik test, metrik per jalan, dan metrik per bin ke artefak |
| P0 | Tetapkan `pci-ml-26.xlsx` sebagai dataset kanonis dan catat checksum |
| P1 | Tangani plateau PCI=100 (indikator no-distress, post-processing, atau two-part model) |
| P1 | Perbaiki early stopping ANN agar group-aware |
| P1 | Validasi ensemble/calibration dengan nested CV, bukan satu test split |
| P1 | Ganti protokol evaluasi ke repeated group splits + cluster bootstrap |
| P2 | Jalankan ulang notebook end-to-end dan SHAP pada model final |
| P2 | Satukan skema `format_version` dan metadata evaluasi |

Detail implementasi, kriteria selesai, dan protokol eksperimen ada di `catatan/rekomendasi-perbaikan.md`.

---

## Lampiran: cara mereproduksi angka utama

> **Catatan 4 Desember 2026.** Artefak protokol single-CV lama (termasuk `*_cv_predictions.csv` yang dipakai skrip di bawah) telah dibersihkan dari working tree. File-nya masih tersimpan di riwayat git pada commit `5f3c74c`, sehingga skrip di bawah mengambilnya langsung dari git. Angka dalam dokumen ini adalah hasil run single-CV lama; untuk angka protokol aktif (5-fold x 10-repeat) lihat `catatan/run-state-2026-12-04.md`.

Simpan skrip berikut sebagai `audit_metrics.py` di root proyek, lalu jalankan dari PowerShell:

```powershell
.venv\Scripts\python.exe audit_metrics.py
```

```python
import io
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base = "models/pci-ml-26_n100_t0.2_s0.01_p0"
pred = "outputs/pci-ml-26_n100_t0.2_s0.01_p0/predictions"
legacy_commit = "5f3c74c"


def legacy_oof(model):
    """Ambil OOF single-CV lama dari riwayat git."""
    path = f"{base}/pci-ml-26_{model}_cv_predictions.csv"
    raw = subprocess.check_output(["git", "show", f"{legacy_commit}:{path}"])
    return pd.read_csv(io.StringIO(raw.decode("utf-8")))


for m in ["rf", "xgb", "ann"]:
    oof = legacy_oof(m)
    test = pd.read_csv(f"{pred}/pci-ml-26_{m}_test_predictions.csv")
    for name, d in [("cv", oof), ("test", test)]:
        y, p = d.actual.values, d.predicted.values
        print(
            m, name,
            "MAE %.4f RMSE %.4f R2 %.4f" % (
                mean_absolute_error(y, p),
                np.sqrt(mean_squared_error(y, p)),
                r2_score(y, p),
            ),
        )

tr = pd.read_csv("datasets/pci-ml-26/n100_t0.2_s0.01_p0/train.csv")
te = pd.read_csv("datasets/pci-ml-26/n100_t0.2_s0.01_p0/test.csv")
gap = abs(tr.PCI.mean() - te.PCI.mean()) + abs(tr.PCI.std() - te.PCI.std())
print("gap", round(gap, 4))
print("train", len(tr), tr.ROAD_ID.nunique(), round(tr.PCI.mean(), 2), round((tr.PCI == 100).mean(), 3))
print("test ", len(te), te.ROAD_ID.nunique(), round(te.PCI.mean(), 2), round((te.PCI == 100).mean(), 3))
```

Untuk bootstrap per jalan (memerlukan prediksi test yang tersimpan):

```python
rng = np.random.default_rng(42)
p = pd.read_csv(f"{pred}/pci-ml-26_rf_test_predictions.csv")[["ROAD_ID", "actual"]]
for m in ["rf", "xgb", "ann"]:
    t = pd.read_csv(f"{pred}/pci-ml-26_{m}_test_predictions.csv")
    p[m] = (t.actual - t.predicted).abs()

# Rata-rata error per jalan, lalu resampel jalan dengan penggantian.
means = p.groupby("ROAD_ID")[["rf", "xgb", "ann"]].mean()
n = len(means)
for a, b in [("xgb", "ann"), ("xgb", "rf"), ("rf", "ann")]:
    diffs = []
    for _ in range(10_000):
        idx = rng.integers(0, n, n)
        sample = means.iloc[idx]
        diffs.append((sample[a] - sample[b]).mean())
    diffs = np.asarray(diffs)
    print(a, "-", b, round(diffs.mean(), 3),
          np.round(np.percentile(diffs, [2.5, 97.5]), 3))
```