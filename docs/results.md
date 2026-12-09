# Hasil Pipeline

Dokumen ini merangkum keluaran akhir eksperimen pada dataset saat ini:
pembagian latih/uji seed 39 (939 segmen latih, 238 segmen uji), protokol
Repeated Stratified Group Cross-Validation 5 fold x 10 repeat dengan
seed 42, dan tiga model RF, XGBoost, dan ANN. Seluruh angka berasal dari
artefak pada folder models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv/ dan
outputs/pci-ml-26_n100_t0.2_s0.01_p0/, yaitu keluaran yang sama dengan
yang ditampilkan pada notebook pci-ml-26.ipynb.

## Tabel Metrik Evaluasi

Metrik cross-validation pada tabel berikut adalah agregat dari 10 repeat.
MAE dan RMSE dinyatakan dalam poin PCI; semakin kecil nilainya semakin
baik. R² semakin dekat ke 1 semakin baik. Kolom Menang adalah banyaknya
repeat tempat model tersebut memiliki MAE terendah.

<div align="center">

| Peringkat | Model | CV MAE mean ± SD | CV RMSE mean | CV R² mean | Menang | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|---|---|---|---|
| 1 | XGBoost | 4.399 ± 0.179 | 7.339 | 0.907 | 9/10 | 2.905 | 4.909 | 0.960 |
| 2 | ANN | 5.084 ± 0.411 | 8.633 | 0.871 | 1/10 | 3.105 | 4.997 | 0.959 |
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

![Diagram batang MAE per repeat model Random Forest](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/03a_mae_per_repeat_rf.png)

![Scatter plot prediksi OOF repeat median model Random Forest](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/03b_prediksi_oof_rf.png)

Model XGBoost memiliki MAE per repeat terendah pada 9 dari 10 repeat.
Sebaran MAE antar-repeat adalah 0.179 poin PCI, atau kurang dari 5% dari
rata-ratanya.

![Diagram batang MAE per repeat model XGBoost](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/04a_mae_per_repeat_xgb.png)

![Scatter plot prediksi OOF repeat median model XGBoost](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/04b_prediksi_oof_xgb.png)

Model ANN berada di peringkat kedua dengan rata-rata MAE 5.084, tetapi
dengan sebaran antar-repeat terbesar (SD 0.411), sehingga kinerjanya
lebih tidak konsisten antar-repeat dibandingkan dua model lainnya.

![Diagram batang MAE per repeat model ANN](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/05a_mae_per_repeat_ann.png)

![Scatter plot prediksi OOF repeat median model ANN](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/05b_prediksi_oof_ann.png)

## Model Terbaik

Model terpilih adalah XGBoost. Pemilihan dilakukan berdasarkan rata-rata
MAE per repeat terendah, yaitu 4.399 poin PCI, dengan standard error
0.057 sehingga batas 1-SE berada pada 4.456. ANN sebagai peringkat kedua
berada pada 5.084, di luar batas tersebut, sehingga tidak diperlukan
penyeimbang (tie-break) untuk menentukan pemenang. Selisih terhadap ANN
adalah 0.684 poin PCI terhadap rata-rata MAE, dan XGBoost memenangkan
9 dari 10 repeat. Pada data uji, XGBoost juga mencatat ketiga metrik
terbaik di antara model yang dievaluasi, yaitu MAE 2.905, RMSE 4.909,
dan R² 0.960. Konsistensi kemenangan pada 9 dari 10 repeat menunjukkan
keunggulan XGBoost tidak bergantung pada satu pembagian fold tertentu.

## Analisis SHAP

Analisis SHAP diterapkan pada model terpilih (XGBoost) terhadap 238
segmen data uji menggunakan TreeExplainer, dengan baseline berupa segmen
tanpa kerusakan yang menghasilkan prediksi 100.20 poin PCI. Kontribusi
terbesar per jenis kerusakan adalah sebagai berikut. Arah negatif berarti
keberadaan kerusakan tersebut cenderung menurunkan prediksi PCI, sedangkan
arah positif berarti sebaliknya, berdasarkan rata-rata nilai SHAP bertanda.

<div align="center">

| Peringkat | Jenis kerusakan | Mean absolute SHAP | Kontribusi | Arah |
|---|---|---|---|---|
| 1 | GATOR_CRACK | 4.350 | 50,8% | Negatif |
| 2 | POTHOLES | 2.546 | 29,8% | Negatif |
| 3 | RUTTING | 0.466 | 5,4% | Negatif |
| 4 | LT_CRACK | 0.418 | 4,9% | Positif |
| 5 | PATCHING | 0.278 | 3,3% | Negatif |

</div>

Dua jenis kerusakan pertama, GATOR_CRACK dan POTHOLES, menyumbangkan
80,6% dari total kontribusi yang diatribusikan per jenis kerusakan.
Ketiga jenis berikutnya masing-masing berada jauh di bawahnya, pada
kisaran 3% sampai 5%. Di luar lima besar, jenis dengan arah positif
berikutnya adalah EDGE_CRACK, RAVELLING, dan POLISH_AGG.

![Grafik kontribusi SHAP per jenis kerusakan pada model XGBoost](../outputs/pci-ml-26_n100_t0.2_s0.01_p0/figures/06_shap_distress_type_importance_xgb.png)

Empat fitur agregat hasil rekayasa dilaporkan terpisah karena nilainya
merupakan penjumlahan kolom kerusakan mentah. Di antara fitur tersebut
TOTAL_DENSITY memiliki kontribusi terbesar (mean absolute SHAP 11.131,
atau 40,7% dari total seluruh fitur), diikuti TOTAL_M (3.538), TOTAL_H
(3.395), dan TOTAL_L (0.609). Keempatnya berarah negatif, sejalan dengan
makna fisiknya: semakin besar total density kerusakan, semakin rendah
prediksi PCI. Hasil numerik lengkap tersedia pada folder
outputs/pci-ml-26_n100_t0.2_s0.01_p0/shap/ dalam bentuk berkas nilai SHAP
per segmen, tabel peringkat jenis kerusakan, tabel peringkat fitur
agregat, dan metadata JSON.
