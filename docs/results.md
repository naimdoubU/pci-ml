# Hasil Pipeline

Dokumen ini merangkum keluaran akhir eksperimen pada dataset saat ini:
pembagian latih/uji seed 39 (939 segmen latih, 238 segmen uji), protokol
Repeated Stratified Group Cross-Validation 5 fold x 10 repeat dengan
seed 42, dan tiga model RF, XGBoost, dan ANN. Seluruh angka berasal dari
artefak pada folder
outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ (konfigurasi
`split_tag` `n100_t0.2_s0.01_p0` dan `cv_tag` `f5_r10_s42_ti20`) serta
`outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/`, yaitu keluaran yang sama
dengan yang ditampilkan pada notebook pci-ml.ipynb.

## Tabel Metrik Evaluasi

Metrik cross-validation pada tabel berikut adalah agregat dari 10 repeat.
MAE dan RMSE dinyatakan dalam poin PCI; semakin kecil nilainya semakin
baik. R² semakin dekat ke 1 semakin baik. Kolom Menang adalah banyaknya
repeat tempat model tersebut memiliki MAE terendah.

<div align="center">

| Peringkat | Model | CV MAE mean ± SD | CV RMSE mean | CV R² mean | Menang | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|---|---|
| 1 | XGBoost | 4.357 ± 0.180 | 7.325 | 0.907 | 10/10 | 2.855 | 4.908 | 0.960 |
| 2 | ANN | 5.084 ± 0.411 | 8.633 | 0.871 | 0/10 | 3.105 | 4.997 | 0.959 |
| 3 | RF | 5.941 ± 0.124 | 9.120 | 0.856 | 0/10 | 3.952 | 6.212 | 0.937 |

</div>

Selisih MAE uji terhadap MAE cross-validation mencerminkan perbedaan
karakteristik data uji (238 segmen dari 7 ruas yang sama sekali tidak ikut
melatih model), sehingga metrik pengujian tidak dipakai untuk memilih
model. Pemilihan model sepenuhnya didasarkan pada metrik
cross-validation.

## Visualisasi Repeated Stratified Group Cross-Validation

Setiap model divisualisasikan dalam dua grafik terpisah. Grafik pertama
adalah diagram batang MAE untuk masing-masing dari 10 repeat, dengan garis
putus-putus sebagai rata-rata seluruh repeat dan batang berwarna lebih gelap
sebagai repeat dengan MAE median. Grafik kedua adalah scatter plot prediksi
out-of-fold untuk repeat median terhadap nilai aktual, diwarnai per fold,
dengan garis ideal y = ŷ sebagai pembanding.

Model RF memiliki MAE per repeat tertinggi di antara ketiga model, dengan
sebaran terpadat (SD 0.124) namun berada pada tingkat galat yang lebih
tinggi secara konsisten.

![Diagram batang MAE per repeat model Random Forest](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/03a_mae_per_repeat_rf.png)

![Scatter plot prediksi OOF repeat median model Random Forest](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/03b_prediksi_oof_rf.png)

Model XGBoost memiliki MAE per repeat terendah pada seluruh 10 repeat.
Sebaran MAE antar-repeat adalah 0.180 poin PCI, atau kurang dari 5% dari
rata-ratanya.

![Diagram batang MAE per repeat model XGBoost](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/04a_mae_per_repeat_xgb.png)

![Scatter plot prediksi OOF repeat median model XGBoost](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/04b_prediksi_oof_xgb.png)

Model ANN berada di peringkat kedua dengan rata-rata MAE 5.084, tetapi
dengan sebaran antar-repeat terbesar (SD 0.411), sehingga kinerjanya
lebih tidak konsisten antar-repeat dibandingkan dua model lainnya.

![Diagram batang MAE per repeat model ANN](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/05a_mae_per_repeat_ann.png)

![Scatter plot prediksi OOF repeat median model ANN](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/05b_prediksi_oof_ann.png)

## Model Terbaik

Model terpilih adalah XGBoost. Pemilihan dilakukan berdasarkan rata-rata
MAE per repeat terendah, yaitu 4.357 poin PCI, dengan standard error
0.057 sehingga batas 1-SE berada pada 4.414. ANN sebagai peringkat kedua
berada pada 5.084, di luar batas tersebut, sehingga tidak diperlukan
penyeimbang (tie-break) untuk menentukan pemenang. Selisih terhadap ANN
adalah 0.727 poin PCI terhadap rata-rata MAE, dan XGBoost memenangkan
10 dari 10 repeat. Pada data uji, XGBoost juga mencatat ketiga metrik
terbaik di antara model yang dievaluasi, yaitu MAE 2.855, RMSE 4.908,
dan R² 0.960. Konsistensi kemenangan pada seluruh 10 repeat menunjukkan
keunggulan XGBoost tidak bergantung pada satu pembagian fold tertentu.

## Analisis SHAP

Analisis SHAP diterapkan pada model terpilih (XGBoost) terhadap 238
segmen data uji menggunakan TreeExplainer. Prediksi model untuk masukan
tanpa kerusakan adalah 100.00 poin PCI setelah pembatasan ke rentang
0–100. Nilai dasar TreeExplainer sebesar 100.20 poin PCI merujuk pada
keluaran model sebelum pembatasan, bukan prediksi untuk segmen tanpa
kerusakan. Kontribusi terbesar per jenis kerusakan adalah sebagai berikut.

<div align="center">

| Peringkat | Jenis kerusakan | Mean absolute SHAP | Kontribusi |
|---|---|---|---|
| 1 | GATOR_CRACK | 4.350 | 50.8% |
| 2 | POTHOLES | 2.546 | 29.8% |
| 3 | RUTTING | 0.466 | 5.4% |
| 4 | LT_CRACK | 0.418 | 4.9% |
| 5 | PATCHING | 0.278 | 3.3% |

</div>

Dua jenis kerusakan pertama, GATOR_CRACK dan POTHOLES, menyumbangkan
80.6% dari total kontribusi yang diatribusikan per jenis kerusakan.
Pangsa 80.6% (pada angka asal, 50.84% + 29.75% = 80.59%) adalah pangsa
pemeringkatan mean absolute SHAP, bukan penurunan fisik perkerasan maupun
bukti kausalitas. Ketiga jenis berikutnya masing-masing berada jauh di
bawahnya, pada kisaran 3% sampai 5%. Di luar lima besar, jenis
berikutnya adalah EDGE_CRACK, RAVELING, dan POLISH_AGG.

![Grafik kontribusi SHAP per jenis kerusakan pada model XGBoost](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/06_shap_distress_type_importance_xgb.png)

Empat fitur agregat hasil rekayasa dilaporkan terpisah karena nilainya
merupakan penjumlahan kolom kerusakan mentah. Di antara fitur tersebut
TOTAL_DENSITY memiliki kontribusi terbesar (mean absolute SHAP 11.131,
atau 40.7% dari total seluruh fitur), diikuti TOTAL_M (3.538), TOTAL_H
(3.395), dan TOTAL_L (0.609). Keempatnya sejalan dengan
makna fisiknya: semakin besar total density kerusakan, semakin rendah
prediksi PCI. Hasil numerik lengkap tersedia pada folder
outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/ dalam bentuk
berkas nilai SHAP per segmen, tabel peringkat jenis kerusakan, tabel
peringkat fitur agregat, dan metadata JSON.

### Contoh perhitungan agregasi SHAP

Pada `distress_type_table` di [shap.py](../src/pci_ml/shap.py), nilai SHAP
per kolom keparasan dikelompokkan menurut jenis kerusakan terlebih dahulu.
Cuplikan berikut menggambarkan urutan perhitungan yang sudah ada, bukan
implementasi baru.

```python
for name, indices in _distress_groups(feature_names).items():
    grouped = values[:, indices].sum(axis=1)
    mean_abs_shap = float(np.abs(grouped).mean())
```

Untuk GATOR_CRACK pada
[shap_values.csv](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_values.csv),
penjumlahan dilakukan per segmen, lalu nilai mutlaknya diambil, baru
direrata atas 238 segmen. Urutan ini tidak menjumlahkan rerata absolut per
kolom keparasan. Dua segmen resmi mengilustrasikan langkah tersebut.

| Segmen | L | M | H | Jumlah per segmen | Absolut |
|---|---|---|---|---|---|
| R002 S003 | -10.4763 | -5.3421 | 0.0000 | -15.8184 | 15.8184 |
| R002 S037 | -13.0019 | 0.0357 | 0.0000 | -12.9662 | 12.9662 |

Angka bertanda pada kolom jumlah hanya pembacaan aritmetika penjumlahan
L, M, dan H, tanpa tafsiran arah SHAP. Rerata absolut GATOR_CRACK atas
238 segmen adalah 4.350, sehingga pangsa pemeringkatannya terhadap jumlah
rerata absolut seluruh 19 jenis kerusakan (8.557, pada
[shap_distress_type_ranking.csv](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_distress_type_ranking.csv))
adalah 4.350/8.557 ≈ 50.8%, sesuai `share_of_total_contribution`.

Pangsa ini terpisah dari `share_of_all_features` pada empat fitur agregat
di
[shap_engineered_ranking.csv](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_engineered_ranking.csv),
yang penyebutnya adalah jumlah mean absolute SHAP seluruh 59 fitur
(TOTAL_DENSITY 40.7%, TOTAL_M 12.9%, TOTAL_H 12.4%, TOTAL_L 2.2%). Kedua
ukuran memakai penyebut berbeda dan tidak dikonversi maupun disatukan.
Tag `n100_t0.2_s0.01_p0`/`f5_r10_s42_ti20` serta rincian baseline dan
jumlah fitur tercatat pada
[shap_meta.json](../outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_meta.json).
