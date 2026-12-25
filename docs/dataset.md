# Dokumentasi Dataset

Dokumen ini menjelaskan asal-usul data, cara pembentukan nilai Pavement
Condition Index (PCI), dan skema kolom berkas masukan pipeline. Ruang
lingkup dokumen berhenti pada titik data siap dimodelkan. Tahapan
pemodelan diuraikan pada [docs/pipeline.md](pipeline.md).

## Gambaran Umum Dataset

Dataset terdiri atas 1.177 segmen jalan pada 34 ruas (ROAD_ID R001 sampai
dengan R034). Identitas setiap segmen ditentukan oleh kombinasi ROAD_ID dan
SEGMENT_ID. Variabel target adalah nilai PCI berskala 0 sampai 100
berdasarkan ASTM D6433 (2024), dengan nilai 100 berarti tanpa kerusakan dan
0 berarti kerusakan terburuk.

Dua berkas .xlsx berkaitan langsung dengan dataset:


<div align="center">

| Berkas | Peran |
|---|---|
| datasets/MASTER-PCI-ML26.xlsx | Workbook sumber berisi seluruh perhitungan PCI dalam bentuk rumus, terdiri atas tujuh sheet |
| datasets/pci-ml-26.xlsx | Hasil ekspor satu sheet ML-Input dari workbook sumber sebagai nilai statis (raw value), menjadi masukan pipeline |

</div>

Pipeline membaca pci-ml-26.xlsx, bukan workbook sumber. Pada berkas ekspor
tersebut terdapat satu sheet, yaitu ML-Input, dengan 1.177 baris dan 60
kolom.

Workbook sumber tersusun atas tujuh sheet berikut:

<div align="center">

| Sheet | Peran |
|---|---|
| Referensi | Metadata jalan (kecamatan, kabupaten/kota, provinsi) |
| QUANTITY | Kuantitas kerusakan mentah beserta dimensi segmen |
| DENSITY | Densitas tiap kerusakan |
| DV-PCI | Rantai perhitungan deduct value hingga PCI |
| ML-Input | Tabel siap pakai untuk pemodelan |
| density-dv-chart (tersembunyi) | Kurva densitas-deduct value hasil digitasi |
| tdv-cdv-chart (tersembunyi) | Kurva koreksi TDV-CDV untuk q = 1 sampai 7 |

</div>

Kedua sheet tersembunyi merupakan tabel lookup yang dipakai langsung oleh
rumus pada sheet DV-PCI.

## Proses Pembuatan Dataset dan Perhitungan PCI

Perhitungan PCI mengacu pada ASTM D6433 (2024) dan dilaksanakan dalam
workbook sumber melalui tahapan berikut.

### 1. Luas Unit Sampel

Luas segmen dihitung sebagai SEGMENT_AREA = LENGTH x WIDTH untuk segmen yang
memiliki kedua nilai tersebut. Pada segmen yang dimensi panjang atau
lebarnya tidak tercantum, luas diambil dari kuantitas kerusakan dibagi dengan densitas kerusakan pada formulir survei.

### 2. Densitas Kerusakan

Densitas setiap kerusakan diperoleh dari kuantitas kerusakan dibagi luas
unit sampel:

$$
\text{density} = \frac{\text{quantity}}{\text{SEGMENT AREA}}
$$

Densitas disimpan sebagai nilai berskala 0 sampai 1, bukan persen.

### 3. Deduct Value (DV)

Setiap densitas dikonversikan menjadi deduct value (DV) berskala 0 sampai
100 melalui kurva pada sheet density-dv-chart, yaitu digitasi kurva
deduct value ASTM D6433. Konversi memakai interpolasi semi-log antara dua
titik kurva terdekat. Densitas di bawah 0,001 ditetapkan bernilai DV = 0,
dan nilai di luar rentang kurva dibatasi pada ujung kurva terdekat.

### 4. Jumlah Deduct Value yang Diizinkan (m)

Jumlah maksimum DV yang diperhitungkan penuh dihitung dengan persamaan
ASTM D6433 berikut, dengan HDV adalah highest deduct value (DV terbesar):

$$
m = 1 + \frac{9}{98} \times (100 - \text{HDV}) \le 10
$$

### 5. Total Deduct Value (TDV)

TDV diperoleh dari jumlah m DV terbesar ditambah bagian fraksional dari DV
berikutnya:

$$
\text{TDV} = \sum_{i=1}^{\lfloor m \rfloor} \text{DV}_i + \text{DV}_{\lfloor m \rfloor + 1} \times \left(m - \lfloor m \rfloor\right)
$$

Apabila jumlah DV yang tersedia kurang dari m, seluruh DV yang tersedia
yang dijumlahkan.

### 6. Penentuan q

Nilai q adalah banyaknya DV yang lebih besar dari 2:

$$
q = n(\text{DV} > 2{,}0)
$$

Kurva koreksi yang tersedia untuk q = 1 sampai 7. Apabila q < 1, nilai TDV
langsung dipakai sebagai CDV. Apabila q > 7, nilai CDV ditetapkan 100
(sehingga PCI = 0). Untuk 1 ≤ q ≤ 7, CDV dicari dari kurva koreksi
berdasarkan pasangan (TDV, q), kecuali bila TDV > 200 maka CDV juga
ditetapkan 100.

### 7. Corrected Deduct Value (CDV) dan Iterasi

Apabila tidak ada DV atau hanya satu DV yang lebih besar dari 2, nilai
TDV langsung dipakai sebagai CDV. Untuk kasus lain dengan 1 ≤ q ≤ 7 dan
TDV ≤ 200, CDV dicari dari kurva koreksi berdasarkan pasangan (TDV, q),
kemudian DV terkecil yang masih lebih besar dari 2,0 diturunkan menjadi
2,0 dan TDV, q, serta CDV dihitung ulang. Langkah tersebut diulangi hingga
q = 1, dan CDV terbesar dari seluruh iterasi ditetapkan sebagai CDV
maksimum.

### 8. Nilai PCI dan Kategori Kondisi

Nilai akhir PCI dihitung sebagai:

$$
\text{PCI} = 100 - \text{CDV}_{\max}
$$

Hasil akhir
seluruh segmen terangkum dalam tujuh kategori kondisi berikut, beserta
jumlah segmen pada masing-masing kategori untuk dataset saat ini:

<div align="center">

| Rentang PCI | Kategori | Jumlah segmen |
|:---:|---|:---:|
| 0 ≤ PCI < 11 | $\color{#808080}{\blacksquare}$ Failed | 32 |
| 11 ≤ PCI < 26 | $\color{#800000}{\blacksquare}$ Serious | 44 |
| 26 ≤ PCI < 41 | $\color{#C00000}{\blacksquare}$ Very Poor | 118 |
| 41 ≤ PCI < 56 | $\color{#FF0000}{\blacksquare}$ Poor | 217 |
| 56 ≤ PCI < 71 | $\color{#FFFF00}{\blacksquare}$ Fair | 240 |
| 71 ≤ PCI < 86 | $\color{#92D050}{\blacksquare}$ Satisfactory | 253 |
| 86 ≤ PCI ≤ 100 | $\color{#00B050}{\blacksquare}$ Good | 273 |

</div>

Implementasi workbook dinyatakan selaras dengan ASTM D6433 (2024) pada
seluruh tahap inti: jenis kerusakan, densitas, konversi DV, persamaan m,
penjumlahan TDV, penentuan q, iterasi CDV, dan batas kategori PCI.

## Skema Kolom Berkas Masukan

Berkas datasets/pci-ml-26.xlsx (sheet ML-Input) memuat 60 kolom dengan
skema berikut.

<div align="center">

| Kolom | Tipe data | Satuan | Keterangan |
|---|---|---|---|
| ROAD_NAME | Teks | - | Nama ruas jalan |
| ROAD_ID | Teks | - | Pengenal ruas jalan, R001 sampai R034 |
| SEGMENT_ID | Teks | - | Pengenal segmen di dalam ruas |
| SEGMENT_AREA | Numerik (float) | m² | Luas segmen, observasi berkisar 129,8 sampai 2.250 |
| 55 kolom kerusakan | Numerik (float) | Sesuai jenis | Kuantitas tiap jenis dan tingkat keparahan kerusakan; satuan mengikuti jenis kerusakan: luas (m²), panjang (m), atau jumlah lubang (POTHOLES) |
| PCI | Numerik (float) | Skor 0-100 | Variabel target hasil perhitungan ASTM D6433 |

</div>

Sebanyak 55 kolom kerusakan terdiri atas 19 jenis kerusakan perkerasan
aspal. Sebanyak 18 jenis memiliki tiga kolom menurut tingkat keparahan
rendah (L), sedang (M), dan tinggi (H). Satu jenis, yaitu POLISH_AGG,
memiliki satu kolom tanpa tingkatan. Konvensi nama kolom adalah
<jenis kerusakan>_<tingkat>, misalnya GATOR_CRACK_L. Selain nama baku
tersebut, pipeline juga menerima penamaan kode nomor ASTM D6433 untuk 19
jenis kerusakan (1L sampai 19H, dan 12 untuk POLISH_AGG, dengan nomor 19
menggabungkan Weathering dan Raveling) termasuk variasi huruf besar/kecil,
garis bawah (1_L), dan nol di depan (01L), yang dinormalisasi otomatis ke
nama baku saat pembersihan data.

## Daftar Jenis Kerusakan

<div align="center">

| No | Kode jenis kerusakan | Kolom tingkat keparahan |
|:---:|---|:---:|
| 1 | GATOR_CRACK | _L, _M, _H |
| 2 | BLEEDING | _L, _M, _H |
| 3 | BLOCK_CRACK | _L, _M, _H |
| 4 | BUMPS_SAGS | _L, _M, _H |
| 5 | CORRUGATION | _L, _M, _H |
| 6 | DEPRESSION | _L, _M, _H |
| 7 | EDGE_CRACK | _L, _M, _H |
| 8 | JOINT_REFL | _L, _M, _H |
| 9 | LANE_SHOULDER | _L, _M, _H |
| 10 | LT_CRACK | _L, _M, _H |
| 11 | PATCHING | _L, _M, _H |
| 12 | POLISH_AGG | tanpa tingkatan (satu kolom) |
| 13 | POTHOLES | _L, _M, _H |
| 14 | RAILROAD | _L, _M, _H |
| 15 | RUTTING | _L, _M, _H |
| 16 | SHOVING | _L, _M, _H |
| 17 | SLIPPAGE_CRACK | _L, _M, _H |
| 18 | SWELL | _L, _M, _H |
| 19 | RAVELING | _L, _M, _H |

</div>

Kolom identitas (ROAD_NAME, ROAD_ID, SEGMENT_ID), kolom SEGMENT_AREA, dan
kolom PCI terpisah dari ke-55 kolom kerusakan. Penanganan kolom-kolom
tersebut di dalam pipeline (pembersihan, konversi density, dan rekayasa
fitur agregat) diuraikan pada bagian 1 di docs/pipeline.md.

## Referensi

Standar teknis utama yang dipakai adalah ASTM D6433 (2024). Berikutnya
adalah publikasi skripsi dan tesis yang menjadi sumber data dan rujukan
studi PCI.

1. ASTM International. (2024). *Practice for roads and parking lots pavement condition index surveys*. https://doi.org/10.1520/D6433-24

2. Abil, A. (2022). *Evaluasi perkerasan jalan menurut metode Bina Marga dan PCI (Pavement Condition Index): Studi kasus Jalan Simpang Pondok–Pidung, Kerinci*. Universitas Jambi. https://repository.unja.ac.id/

3. Aghniya, N. (2023). *Evaluasi kondisi perkerasan dengan metode Pavement Condition Index (PCI) dan metode mekanistik-empirik pada Jalan Kapten Haryadi, Sleman*. Universitas Islam Indonesia. https://dspace.uii.ac.id/handle/123456789/46709

4. Ahmadi, Z. (2024). *Analisis kerusakan jalan dengan metode Pavement Condition Index (PCI) dan metode Surface Distress Index (SDI): Studi kasus Jalan Silago Kecamatan IX Koto Kabupaten Dharmasraya STA 36+000–38+000*. Universitas Muhammadiyah Sumatera Barat. https://eprints.umsb.ac.id/3466/

5. Anggriawan, E. A. (2019). *Analisis kerusakan jalan dengan metode Pavement Condition Index (PCI) dan rencana anggaran biaya perbaikan*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/30125

6. Aprian P. S., Z. (2019). *Analisis kondisi kerusakan jalan perkerasan lentur pada lapis permukaan Jalan Gombong–Puring menggunakan metode Pavement Condition Index (PCI)*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/28922

7. Asdin, A. (2023). *Analisis kerusakan pada perkerasan jalan menggunakan metode Bina Marga dan PCI: Studi kasus Jalan Raya Gerung Lembar*. Universitas Muhammadiyah Mataram. https://repository.ummat.ac.id/7493/

8. Aziz, M. F. (2017). *Analisis kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI): Studi kasus ruas jalan Kabupaten Sleman Yogyakarta*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/10835

9. Darmawati, D. (2021). *Analisa kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI) dan metode Surface Distress Index (SDI): Studi kasus Jalan Pekanbaru–Taluk Kuantan*. Universitas Islam Riau. https://repository.uir.ac.id/17915/

10. Dewi, S. (2017). *Analisis kondisi kerusakan jalan pada lapis permukaan dengan metode Pavement Condition Index (PCI)*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/11132

11. Fajri, D. R. (2022). *Menurut metode Bina Marga dan metode PCI (Pavement Condition Index) Jalan Raya Lintau–Payakumbuh*. Universitas Muhammadiyah Sumatera Barat. https://eprints.umsb.ac.id/722/

12. Harahap, R. H. (2017). *Analisis kondisi kerusakan jalan pada lapis permukaan perkerasan lentur menggunakan metode Pavement Condition Index*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/11130

13. Hardiatman, D. (2016). *Analisis kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI): Studi kasus Ruas Jalan Goa Selarong, Guwosari, Bantul Yogyakarta*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/7178

14. Kurniawan, R. (2016). *Analisa kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI)*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/7200

15. Lamadi, F. S. (2019). *Analisis tingkat kerusakan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI)*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/28860

16. Marampa, I. C. (2025). *Analisis kerusakan jalan dengan metode Pavement Condition Index (PCI) dan strategi penanganannya pada Ruas Jalan Puri Gading Kelurahan Jimbaran*. Politeknik Negeri Bali. https://repository.pnb.ac.id/id/eprint/20187/

17. Pandiangan, F. J. (2025). *Evaluasi kerusakan lapis perkerasan jalan lentur menggunakan metode Pavement Condition Index (PCI)*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/27977

18. Pramono, T. W. (2016). *Analisis kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI): Studi kasus Jalan Imogiri Timur, Bantul, Yogyakarta*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/4611

19. Prasdianto, D. A., & Palwa, S. A. (2024). *Evaluasi nilai perkerasan jalan dengan metode PCI (Pavement Condition Index) dan IRI (International Roughness Index): Studi kasus Jalan Nasional Batas Kota Surakarta–Kartasura, KM 0+920–KM 2+120*. Universitas Islam Sultan Agung Semarang. https://repository.unissula.ac.id/34415/

20. Pratama, W. H. (2022). *Tinjauan kerusakan jalan dengan menggunakan metode Pavement Condition Index (PCI) dan metode Bina Marga: Studi kasus Ruas Jalan Subarang Taram, Kabupaten Lima Puluh Kota (STA 0+000–STA 1+000)*. Universitas Muhammadiyah Sumatera Barat. https://eprints.umsb.ac.id/878/

21. Purba, J. F. (2025). *Evaluasi kerusakan lapis perkerasan lentur pada Jalan Panglima Denai, Kecamatan Medan Amplas menggunakan metode Pavement Condition Index (PCI) dan metode Bina Marga*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/28986

22. Purnomo, A. J. (2017). *Analisis kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI): Studi kasus Ruas Jalan Piyungan Prambanan Srimartani, Piyungan Bantul Daerah Istimewa Yogyakarta*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/10910

23. Satria, R. (2024). *Analisis kerusakan jalan dengan metode Pavement Condition Index (PCI) dan metode Surface Distress Index (SDI): Studi kasus Jalan Padang Lua–Maninjau STA 08+000–10+000*. Universitas Muhammadiyah Sumatera Barat. https://eprints.umsb.ac.id/3442/

24. Silaban, M. P. (2023). *Analisis kerusakan perkerasan jalan dengan metode Pavement Condition Index (PCI)*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/22195

25. Sinaga, D. (2024). *Evaluasi kerusakan lapis perkerasan lentur jalan menggunakan metode Pavement Condition Index (PCI): Studi kasus Jalan Kapten Sumarsono*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/25508

26. Siringoringo, J. A. S. (2024). *Evaluasi kerusakan lapis perkerasan lentur menggunakan metode Pavement Condition Index (PCI) dan metode Bina Marga*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/25506

27. Situmorang, P. G. (2025). *Analisis tingkat kerusakan perkerasan lentur sebagai dasar penentuan perbaikan dengan metode Pavement Condition Index pada Jalan Dolok Sanggul Siborong Borong*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/28978

28. Suci, R. A. I. (2026). *Evaluasi tingkat kerusakan jalan pada lapis perkerasan lentur menggunakan metode Pavement Condition Index (PCI): Studi kasus Jalan Sedayu–Pajangan Bantul Yogyakarta*. Institut Teknologi Nasional Yogyakarta. https://repository.itny.ac.id

29. Sulkhan, M. (2023). *Analisa kerusakan pada perkerasan lentur menggunakan metode PCI dan Bina Marga pada Ruas Jalan Guru Bangkol*. Universitas Muhammadiyah Mataram. https://repository.ummat.ac.id/6453/

30. Syafrizal, M. H. (2025). *Analisis kerusakan jalan pada perkerasan lentur di Jalan Veteran Pasar 10 Helvetia dengan menggunakan metode PCI (studi kasus)*. Universitas Muhammadiyah Sumatera Utara. https://repository.umsu.ac.id/handle/123456789/27904

31. Syah, F. F. (2022). *Evaluasi kondisi perkerasan jalan menurut metode Bina Marga dan PCI (Pavement Condition Index): Studi kasus Jalan Raya Batusangkar–Lintau STA 28+000 sampai 30+000*. Universitas Muhammadiyah Sumatera Barat. https://eprints.umsb.ac.id/783/

32. Wulansari, H. A. (2025). *Evaluasi tingkat kerusakan jalan dengan metode Pavement Condition Index: Studi kasus Ruas Jalan SP. Kayu Besar Kualanamu*. Universitas Medan Area. https://repositori.uma.ac.id/handle/123456789/27976

33. Yesmita, T. (2022). *Evaluasi kondisi perkerasan jalan menurut metode Bina Marga dan metode Pavement Condition Index (PCI): Jalan Kapau, Kecamatan Tilatang Kamang, Provinsi Sumatera Barat*. Universitas Muhammadiyah Sumatera Barat. https://eprints.umsb.ac.id/816/

34. Yusuf, M. A. (2018). *Penilaian kondisi kerusakan jalan pada lapis permukaan menggunakan metode Pavement Condition Index (PCI)*. Universitas Muhammadiyah Yogyakarta. https://repository.umy.ac.id/handle/123456789/22536
