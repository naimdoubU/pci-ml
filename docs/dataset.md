# Dokumentasi Dataset

Dokumen ini menjelaskan asal-usul data, cara pembentukan nilai Pavement
Condition Index (PCI), dan skema kolom berkas masukan pipeline. Ruang
lingkup dokumen berhenti pada titik data siap dimodelkan; tahapan
pemodelan diuraikan pada docs/pipeline.md.

## Gambaran Umum Dataset

Dataset terdiri atas 1.177 segmen jalan pada 34 ruas (ROAD_ID R001 sampai
dengan R034). Identitas setiap segmen ditentukan oleh kombinasi ROAD_ID dan
SEGMENT_ID. Variabel target adalah nilai PCI berskala 0 sampai 100
berdasarkan ASTM D6433 (2024), dengan nilai 100 berarti tanpa kerusakan dan
0 berarti kerusakan terburuk.

Dua berkas .xlsx berkaitan langsung dengan dataset:

| Berkas | Peran |
|---|---|
| datasets/MASTER-PCI-ML26.xlsx | Workbook sumber berisi seluruh perhitungan PCI dalam bentuk rumus, terdiri atas tujuh sheet |
| datasets/pci-ml-26.xlsx | Hasil ekspor satu sheet ML-Input dari workbook sumber sebagai nilai statis (raw value), menjadi masukan pipeline |

Pipeline membaca pci-ml-26.xlsx, bukan workbook sumber. Pada berkas ekspor
tersebut terdapat satu sheet, yaitu ML-Input, dengan 1.177 baris dan 60
kolom. Kolom AREA pada workbook sumber muncul sebagai SEGMENT_AREA pada
berkas ekspor.

Workbook sumber tersusun atas tujuh sheet berikut:

| Sheet | Peran |
|---|---|
| Referensi | Metadata jalan (kecamatan, kabupaten/kota, provinsi) dan keterangan metodologis luas segmen |
| QUANTITY | Kuantitas kerusakan mentah beserta dimensi segmen |
| DENSITY | Densitas tiap kerusakan |
| DV-PCI | Rantai perhitungan deduct value hingga PCI |
| ML-Input | Tabel siap pakai untuk pemodelan |
| density-dv-chart (tersembunyi) | Kurva densitas-deduct value hasil digitasi |
| tdv-cdv-chart (tersembunyi) | Kurva koreksi TDV-CDV untuk q = 1 sampai 7 |

Kedua sheet tersembunyi merupakan tabel lookup yang dipakai langsung oleh
rumus pada sheet DV-PCI.

## Proses Pembuatan Dataset dan Perhitungan PCI

Perhitungan PCI mengacu pada ASTM D6433 (2024) dan dilaksanakan dalam
workbook sumber melalui tahapan berikut.

### 1. Luas Unit Sampel

Luas segmen dihitung sebagai AREA = LENGTH x WIDTH untuk segmen yang
memiliki kedua nilai tersebut. Pada segmen yang dimensi panjang atau
lebarnya tidak tercantum, luas diambil dari kuantitas kerusakan pada
formulir survei. Dasar pertimbangan tersebut tercatat pada sheet Referensi
agar dapat diperiksa kembali.

### 2. Densitas Kerusakan

Densitas setiap kerusakan diperoleh dari kuantitas kerusakan dibagi luas
unit sampel:

    density = quantity / AREA

Densitas disimpan sebagai nilai berskala 0 sampai 1, bukan persen.

### 3. Deduct Value (DV)

Setiap densitas dikonversikan menjadi deduct value (DV) berskala 0 sampai
100 melalui kurva pada sheet density-dv-chart, yaitu digitasi kurva
deduct value ASTM D6433. Konversi memakai interpolasi semi-log antara dua
titik kurva terdekat. Densitas di bawah 0,001 ditetapkan bernilai DV = 0,
dan nilai di luar rentang kurva dibatasi pada ujung kurva terdekat.

### 4. Jumlah Deduct Value yang Diizinkan (m)

Jumlah maksimum DV yang diperhitungkan penuh dihitung dengan persamaan
ASTM D6433 berikut, dengan HDV adalah DV terbesar:

    m = 1 + (9/98) x (100 - HDV), dibatasi maksimum 10

### 5. Total Deduct Value (TDV)

TDV diperoleh dari jumlah m DV terbesar ditambah bagian fraksional dari DV
berikutnya:

    TDV = jumlah DV terbesar sebanyak floor(m)
        + DV terbesar berikutnya x (m - floor(m))

Apabila jumlah DV yang tersedia kurang dari m, seluruh DV yang tersedia
yang dijumlahkan.

### 6. Penentuan q

Nilai q adalah banyaknya DV yang lebih besar dari 2,0, dibatasi pada
rentang kurva koreksi q = 1 sampai 7:

    q = clamp(jumlah DV > 2,0; minimum 1; maksimum 7)

### 7. Corrected Deduct Value (CDV) dan Iterasi

Apabila tidak ada DV atau hanya satu DV yang lebih besar dari 2,0, nilai
TDV langsung dipakai sebagai CDV. Pada kasus lain, CDV dicari dari kurva
koreksi berdasarkan pasangan (TDV, q), kemudian DV terkecil yang masih
lebih besar dari 2,0 diturunkan menjadi 2,0 dan TDV, q, serta CDV dihitung
ulang. Langkah tersebut diulangi hingga q = 1, dan CDV terbesar dari
seluruh iterasi ditetapkan sebagai CDV maksimum.

### 8. Nilai PCI dan Kategori Kondisi

Nilai akhir PCI dihitung sebagai PCI = 100 - CDV maksimum. Hasil akhir
seluruh segmen terangkum dalam tujuh kategori kondisi berikut, beserta
jumlah segmen pada masing-masing kategori untuk dataset saat ini:

| Rentang PCI | Kategori | Jumlah segmen saat ini |
|---|---|---|
| 0-10 | Failed | 31 |
| 11-25 | Serious | 41 |
| 26-40 | Very Poor | 110 |
| 41-55 | Poor | 215 |
| 56-70 | Fair | 242 |
| 71-85 | Satisfactory | 253 |
| 86-100 | Good | 285 |

Implementasi workbook dinyatakan selaras dengan ASTM D6433 (2024) pada
seluruh tahap inti: jenis kerusakan, densitas, konversi DV, persamaan m,
penjumlahan TDV, penentuan q, iterasi CDV, dan batas kategori PCI.

## Skema Kolom Berkas Masukan

Berkas datasets/pci-ml-26.xlsx (sheet ML-Input) memuat 60 kolom dengan
skema berikut.

| Kolom | Tipe data | Satuan | Keterangan |
|---|---|---|---|
| ROAD_NAME | Teks | - | Nama ruas jalan |
| ROAD_ID | Teks | - | Pengenal ruas jalan, R001 sampai R034 |
| SEGMENT_ID | Teks | - | Pengenal segmen di dalam ruas |
| SEGMENT_AREA | Numerik (float) | m2 | Luas segmen, observasi berkisar 129,8 sampai 2.250 |
| 55 kolom kerusakan | Numerik (float) | Kuantitas mentah | Kuantitas tiap jenis dan tingkat keparahan kerusakan; satuan mengikuti jenis kerusakan (luas, panjang, atau jumlah) |
| PCI | Numerik (float) | Skor 0-100 | Variabel target hasil perhitungan ASTM D6433 |

Sebanyak 55 kolom kerusakan terdiri atas 19 jenis kerusakan perkerasan
aspal. Sebanyak 18 jenis memiliki tiga kolom menurut tingkat keparahan
rendah (L), sedang (M), dan tinggi (H). Satu jenis, yaitu POLISH_AGG,
memiliki satu kolom tanpa tingkatan. Konvensi nama kolom adalah
<jenis kerusakan>_<tingkat>, misalnya GATOR_CRACK_L.

## Daftar Jenis Kerusakan

| No | Kode jenis kerusakan | Kolom tingkat keparahan |
|---|---|---|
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
| 19 | RAVELLING | _L, _M, _H |

Kolom identitas (ROAD_NAME, ROAD_ID, SEGMENT_ID), kolom SEGMENT_AREA, dan
kolom PCI terpisah dari ke-55 kolom kerusakan. Penanganan kolom-kolom
tersebut di dalam pipeline — pembersihan, konversi density, dan rekayasa
fitur agregat — diuraikan pada Tahap 1 di docs/pipeline.md.

## Referensi

Standar teknis utama:

1. ASTM D6433. (2024). Practice for Roads and Parking Lots Pavement
   Condition Index Surveys. ASTM International.
   https://doi.org/10.1520/D6433-24

Referensi pendukung berupa studi penerapan metode PCI pada ruas jalan di
berbagai wilayah Indonesia (skripsi, tesis, dan laporan penelitian,
2015-2026) meliputi:

2. Abil, A. (2022). Evaluasi Perkerasan Jalan Menurut Metode Bina Marga
   dan PCI (Studi Kasus: Jalan Simpang Pondok - Pidung, Kerinci).
   Universitas Jambi.
3. Aghniya, N. (2023). Evaluasi Kondisi Perkerasan dengan Metode PCI dan
   Metode Mekanistik-Empirik pada Jalan Kapten Haryadi, Sleman.
   Universitas Islam Indonesia.
4. Anggriawan, E. A. (2019). Analisis Kerusakan Jalan dengan Metode
   Pavement Condition Index (PCI) dan Rencana Anggaran Biaya Perbaikan.
   Universitas Muhammadiyah Yogyakarta.
5. Aprian P. S, Z. (2019). Analisis Kondisi Kerusakan Jalan Perkerasan
   Lentur pada Lapis Permukaan Jalan Gombong - Puring Menggunakan Metode
   Pavement Condition Index (PCI). Universitas Muhammadiyah Yogyakarta.
6. Asdin, A. (2023). Analisis Kerusakan pada Perkerasan Jalan Menggunakan
   Metode Bina Marga dan PCI (Studi Kasus: Jalan Raya Gerung Lembar).
   Universitas Muhammadiyah Mataram.
7. Aziz, M. F. (2017). Analisis Kondisi Kerusakan Jalan pada Lapis
   Permukaan Menggunakan Metode Pavement Condition Index (PCI) (Studi
   Kasus Ruas Jalan Kabupaten Sleman Yogyakarta).
   Universitas Muhammadiyah Yogyakarta.
8. Darmawati, D. (2021). Analisa Kondisi Kerusakan Jalan pada Lapis
   Permukaan Menggunakan Metode Pavement Condition Index (PCI) dan Metode
   Surface Distress Index (SDI). Universitas Islam Riau.
9. Dewi, S. (2017). Analisis Kondisi Kerusakan Jalan pada Lapis Permukaan
   dengan Metode Pavement Condition Index (PCI).
   Universitas Muhammadiyah Yogyakarta.
10. Dicky, R. F. (2022). Menurut Metode Bina Marga dan Metode PCI Jalan
    Raya Lintau - Payakumbuh. Universitas Muhammadiyah Sumatera Barat.
11. Fajri, F. S. (2022). Evaluasi Kondisi Perkerasan Jalan Menurut Metode
    Bina Marga dan PCI (Studi Kasus: Jalan Raya Batusangkar - Lintau).
    Universitas Muhammadiyah Sumatera Barat.
12. Harahap, R. H. (2017). Analisis Kondisi Kerusakan Jalan pada Lapis
    Permukaan Perkerasan Lentur Menggunakan Metode Pavement Condition
    Index (PCI). Universitas Muhammadiyah Yogyakarta.
13. Hardiatman, D. (2016). Analisis Kondisi Kerusakan Jalan pada Lapis
    Permukaan Menggunakan Metode Pavement Condition Index (PCI) (Studi
    Kasus: Ruas Jalan Goa Selarong, Guwosari, Bantul Yogyakarta).
    Universitas Muhammadiyah Yogyakarta.
14. Kurniawan, R. (2015). Analisa Kondisi Kerusakan Jalan pada Lapis
    Permukaan Menggunakan Metode Pavement Condition Index (PCI).
    Universitas Muhammadiyah Yogyakarta.
15. Lamadi, F. S. (2019). Analisis Tingkat Kerusakan pada Lapis Permukaan
    Menggunakan Metode Pavement Condition Index (PCI).
    Universitas Muhammadiyah Yogyakarta.
16. Marampa, I. C. (2025). Analisis Kerusakan Jalan dengan Metode
    Pavement Condition Index (PCI) dan Strategi Penanganannya pada Ruas
    Jalan Puri Gading Kelurahan Jimbaran. Politeknik Negeri Bali.
17. Pandiangan, F. J. (2025). Evaluasi Kerusakan Lapis Perkerasan Jalan
    Lentur Menggunakan Metode Pavement Condition Index (PCI).
    Universitas Medan Area.
18. Pramono, T. W. (2016). Analisis Kondisi Kerusakan Jalan pada Lapis
    Permukaan Menggunakan Metode Pavement Condition Index (PCI) (Studi
    Kasus: Jalan Imogiri Timur, Bantul, Yogyakarta).
    Universitas Muhammadiyah Yogyakarta.
19. Prasdianto, D. A., & Palwa, S. A. (2024). Evaluasi Nilai Perkerasan
    Jalan dengan Metode PCI dan IRI (Studi Kasus: Jalan Nasional Batas
    Kota Surakarta - Kartasura, KM 0+920 - KM 2+120).
    Universitas Islam Sultan Agung Semarang.
20. Purba, J. F. (2025). Evaluasi Kerusakan Lapis Perkerasan Lentur pada
    Jalan Panglima Denai, Kecamatan Medan Amplas Menggunakan Metode
    Pavement Condition Index (PCI) dan Metode Bina Marga.
    Universitas Medan Area.
21. Purnomo, A. J. (2017). Analisis Kondisi Kerusakan Jalan pada Lapis
    Permukaan Menggunakan Metode Pavement Condition Index (PCI) (Studi
    Kasus: Jalan Piyungan Prambanan Srimartani, Yogyakarta).
    Universitas Muhammadiyah Yogyakarta.
22. Revi, S. (2024). Analisis Kerusakan Jalan dengan Metode Pavement
    Condition Index (PCI) dan Metode Surface Distress Index (SDI)
    (Studi Kasus Jalan Padang Lua - Maninjau). Universitas Muhammadiyah
    Sumatera Barat.
23. Silaban, M. P. (2023). Analisis Kerusakan Perkerasan Jalan dengan
    Metode Pavement Condition Index (PCI). Universitas Medan Area.
24. Sinaga, D. (2024). Evaluasi Kerusakan Lapis Perkerasan Lentur Jalan
    Menggunakan Metode Pavement Condition Index (PCI) (Studi Kasus: Jalan
    Kapten Sumarsono). Universitas Medan Area.
25. Siringoringo, J. A. S. (2024). Evaluasi Kerusakan Lapis Perkerasan
    Jalan Lentur Menggunakan Metode Pavement Condition Index (PCI) dan
    Metode Bina Marga (Studi Kasus Jalan Kapten Sumarsono).
    Universitas Medan Area.
26. Situmorang, P. G. (2025). Analisis Tingkat Kerusakan Perkerasan Lentur
    sebagai Dasar Penentuan Perbaikan dengan Metode Pavement Condition
    Index pada Jalan Dolok Sanggul Siborong Borong.
    Universitas Medan Area.
27. Suci, R. A. I. (2026). Evaluasi Tingkat Kerusakan Jalan pada Lapis
    Perkerasan Lentur Menggunakan Metode Pavement Condition Index (PCI)
    (Studi Kasus: Jalan Sedayu - Pajangan Bantul Yogyakarta).
    Institut Teknologi Nasional Yogyakarta.
28. Sulkhan, M. (2023). Analisa Kerusakan pada Perkerasan Lentur
    Menggunakan Metode PCI dan Bina Marga pada Ruas Jalan Guru Bangkol.
    Universitas Muhammadiyah Mataram.
29. Syafrizal, M. H. (2025). Analisis Kerusakan Jalan pada Perkerasan
    Lentur di Jalan Veteran Pasar 10 Helvetia dengan Menggunakan Metode
    PCI (Studi Kasus). Universitas Muhammadiyah Sumatera Utara.
30. Tiara, Y. (2022). Evaluasi Kondisi Perkerasan Jalan Menurut Metode
    Bina Marga dan Metode Pavement Condition Index (PCI), Jalan Kapau,
    Kecamatan Tilatang Kamang, Provinsi Sumatera Barat.
    Universitas Muhammadiyah Sumatera Barat.
31. Wendi, H. P. (2022). Tinjauan Kerusakan Jalan dengan Menggunakan
    Metode Pavement Condition Index (PCI) dan Metode Bina Marga (Studi
    Kasus Ruas Jalan Subarang Taram). Universitas Muhammadiyah Sumatera
    Barat.
32. Wulansari, H. A. (2025). Evaluasi Tingkat Kerusakan Jalan dengan
    Metode Pavement Condition Index (PCI) (Studi Kasus Ruas Jalan
    SP. Kayu Besar Kualanamu). Universitas Medan Area.
33. Yuniar, D. (2023). Analisis Hubungan antara Nilai Pavement Condition
    Index (PCI) dan Surface Distress Index (SDI) terhadap Kerusakan Jalan
    pada Ruas Jalan Raya Narogong. Universitas Mercu Buana Bekasi.
34. Yusuf, M. A. (2018). Penilaian Kondisi Kerusakan Jalan pada Lapis
    Permukaan Menggunakan Metode Pavement Condition Index (PCI).
    Universitas Muhammadiyah Yogyakarta.
35. Zean, A. (2024). Analisis Kerusakan Jalan dengan Metode Pavement
    Condition Index (PCI) dan Metode Surface Distress Index (SDI)
    (Studi Kasus Jalan Silago). Universitas Muhammadiyah Sumatera Barat.
