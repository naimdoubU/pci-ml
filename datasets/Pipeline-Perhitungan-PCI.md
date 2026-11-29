# Alur Perhitungan *Pavement Condition Index* (PCI) pada Dataset `MASTER-PCI-ML26`


## 1. Tujuan dan ruang lingkup

Dokumen ini disusun untuk keperluan penelusuran atas proses pembentukan nilai
PCI dalam dataset. Ruang lingkupnya meliputi:

1. struktur data dan sumber kuantitas kerusakan;
2. tahapan perhitungan PCI sesuai ASTM D6433 (2024);
3. implementasi perhitungan dalam workbook;
4. pemeriksaan konsistensi dan validasi hasil;
5. ketentuan penggunaan dataset untuk pemodelan.

---

## 2. Struktur data

Dataset terdiri atas **1.177 segmen** pada **34 ruas jalan** (`R001`–`R034`).
Identitas setiap segmen adalah kombinasi `ROAD_ID` dan `SEGMENT_ID`.

| Komponen | Keterangan |
|---|---|
| `ROAD_NAME`, `ROAD_ID`, `SEGMENT_ID` | Identitas lokasi |
| `LENGTH`, `WIDTH`, `AREA` | Dimensi dan luas unit sampel |
| 55 kolom kerusakan | 19 jenis kerusakan perkerasan aspal dengan tingkat rendah/sedang/tinggi (L/M/H); `POLISH_AGG` tanpa tingkatan |
| `PCI` | Target, rentang 0–100 |

Workbook `MASTER-PCI-ML26.xlsx` disusun atas tujuh sheet:

| Sheet | Status | Peran |
|---|---|---|
| `Referensi` | terlihat | Metadata jalan dan catatan metodologis pada `A35:A36` |
| `QUANTITY` | terlihat | Kuantitas kerusakan mentah beserta dimensi segmen |
| `DENSITY` | terlihat | Densitas tiap kerusakan |
| `DV-PCI` | terlihat | Rantai perhitungan deduct value hingga PCI |
| `ML-Input` | terlihat | Tabel siap pakai untuk pemodelan |
| `density-dv-chart` | tersembunyi | Kurva densitas–deduct value hasil digitasi |
| `tdv-cdv-chart` | tersembunyi | Kurva koreksi `TDV`–`CDV` untuk `q = 1…7` |

Kedua sheet tersembunyi dipertahankan karena merupakan tabel lookup yang
dipakai langsung oleh rumus pada sheet `DV-PCI`.

---

## 3. Prosedur perhitungan PCI

### 3.1 Luas unit sampel

Luas segmen dihitung sebagai `AREA = LENGTH × WIDTH` untuk 1.137 segmen yang
memiliki kedua nilai tersebut. Pada 40 segmen yang `LENGTH`/`WIDTH`-nya tidak
tercantum, luas diambil dari kuantitas kerusakan pada formulir survei. Catatan
ini diletakkan pada sheet `Referensi`, sel `A35:A36`, agar dapat diverifikasi
pembaca.

### 3.2 Densitas kerusakan

Sesuai ASTM D6433 (2024), densitas diperoleh dari kuantitas kerusakan dibagi
luas unit sampel:

```
density = quantity / AREA
```

Densitas disimpan sebagai nilai 0–1, bukan dalam persen. Kurva deduct value yang
didigitasi menggunakan skala yang sama, sehingga konversi tidak
mengubah hasil. Pemeriksaan menunjukkan seluruh 64.735 sel densitas berada
dalam rentang 0–1; tidak ada nilai negatif, kosong, atau melebihi luas segmen.

### 3.3 *Deduct Value* (DV)

Setiap densitas dikonversikan menjadi DV (0–100) melalui kurva pada sheet
`density-dv-chart`. Kurva tersebut merupakan digitasi dari kurva deduct value
kerusakan dalam ASTM D6433 (2024). Interpolasi semi-log digunakan:

```
DV = DV_rendah + (DV_tinggi − DV_rendah)
               × (log10(density) − log10(d_rendah))
                 / (log10(d_tinggi) − log10(d_rendah))
```

Nilai densitas di bawah 0,001 ditetapkan sebagai `DV = 0`, dan nilai di luar
rentang kurva di-clamp ke batas kurva.

### 3.4 Jumlah *Deduct Value* yang diizinkan (`m`)

Persamaan 4 ASTM D6433 (2024) diterapkan:

```
m = 1 + (9/98) × (100 − HDV) ≤ 10
```



### 3.5 *Total Deduct Value* (TDV)

Hanya `m` DV terbesar beserta bagian fraksional dari DV berikutnya
yang dijumlahkan, sebagaimana diharuskan ASTM D6433 (2024):

```
TDV = Σ LARGE(DV, SEQUENCE(FLOOR(m)))
    + LARGE(DV, FLOOR(m)+1) × (m − FLOOR(m))
```

Apabila jumlah DV yang tersedia kurang dari `m`, semua DV dipakai.

### 3.6 Penentuan `q` (jumlah *deduct value* yang diperhitungkan)

Nilai `q` ditetapkan sebagai banyaknya DV dengan nilai lebih besar dari
2,0, dengan rentang kurva koreksi `q = 1…7`:

```
q = clamp(jumlah DV > 2,0, 1, 7)
```

### 3.7 *Corrected Deduct Value* (CDV) dan iterasi

Untuk kasus dengan tidak ada atau hanya satu DV di atas 2,0, `TDV`
dipakai langsung sebagai `CDV`. Untuk kasus lainnya, iterasi
dilakukan:

1. mencari CDV dari kurva koreksi pada `tdv-cdv-chart` berdasarkan pasangan
   `(TDV, q)`;
2. menurunkan **DV terkecil yang masih lebih besar dari 2,0** menjadi
   2,0;
3. menghitung ulang `TDV`, `q`, dan CDV;
4. mengulangi langkah 1–3 hingga `q = 1`;
5. memilih CDV terbesar dari seluruh iterasi sebagai `MAX CDV`.



### 3.8 PCI dan kategori

Nilai akhir dihitung sebagai:

```
PCI = 100 − MAX CDV
```

Kategori kondisi terdiri atas tujuh kelas: 0–10 `Failed`, 11–25 `Serious`,
26–40 `Very Poor`, 41–55 `Poor`, 56–70 `Fair`, 71–85 `Satisfactory`, dan
86–100 `Good`.

---


## 4. Kesesuaian *workbook* dengan ASTM D6433 (2024)

Implementasi *workbook* dibandingkan dengan prosedur dalam ASTM D6433 (2024)
sebagai berikut.

| Aspek | ASTM D6433 (2024) | Implementasi dalam workbook | Kesamaan |
|---|---|---|---|
| Jenis kerusakan | 19 jenis kerusakan perkerasan aspal dengan tingkat L/M/H | Sama; `POLISH_AGG` tanpa tingkatan | Sama |
| Densitas | Kuantitas kerusakan dibagi luas unit sampel | `quantity / AREA`, disimpan sebagai nilai 0–1 | Sama |
| Deduct value (DV) individual | Dari kurva deduct value kerusakan | Interpolasi semi-log pada kurva digitasi | Sesuai secara konsep |
| `m` | `1 + (9/98)(100 − HDV) ≤ 10` | `MIN(10, 1 + (9/98)(100 − MAX(DV)))` | Sama |
| `TDV` | `m` DV terbesar ditambah bagian fraksional berikutnya | `SUM(LARGE(...)) + LARGE(...) × fraksi` | Sama |
| `q` | Banyaknya DV > 2,0, kurva `q = 1…7` | `clamp(jumlah DV > 2,0, 1, 7)` | Sama |
| Kasus `q ≤ 1` | `CDV = TDV` | Diterapkan pada rumus `DV-PCI!BI` | Sama |
| Iterasi CDV | DV terkecil > 2,0 diturunkan ke 2,0 hingga `q = 1`; CDV terbesar diambil | `BYROW + REDUCE` pada `DV-PCI!BI` | Sama |
| PCI | `100 − max CDV` | `100 − BI` | Sama |
| Kategori kondisi | Tujuh kelas | Tujuh kelas dengan batas identik | Sama |

Dengan demikian, seluruh tahap inti yang diterapkan telah selaras dengan
ASTM D6433 (2024).


---

## 5. Referensi



1. ASTM D6433. (2024). *Practice for Roads and Parking Lots Pavement Condition Index Surveys*. ASTM International. https://doi.org/10.1520/D6433-24
2. Abil, A. (2022). EVALUASI PERKERASAN JALAN MENURUT METODE BINA MARGA DAN PCI (PAVEMENT CONDITION INDEX) (Studi Kasus: Jalan Simpang Pondok – Pidung, Kerinci) [Other, UNIVERSITAS JAMBI]. https://repository.unja.ac.id/
3. Aghniya, N. (2023). Evaluasi Kondisi Perkerasan dengan Metode Pavement Condition Index (PCI) dan Metode Mekanistik-empirik pada Jalan Kapten Haryadi, Sleman [Thesis, Universitas Islam Indonesia]. https://dspace.uii.ac.id/handle/123456789/46709
4. Anggriawan, E. A. (2019). ANALISIS KERUSAKAN JALAN DENGAN METODE PAVEMENT CONDITION INDEX (PCI) DAN RENCANA ANGGARAN BIAYA PERBAIKAN. https://repository.umy.ac.id/handle/123456789/30125
5. Aprian P. S, Z. (2019). ANALISIS KONDISI KERUSAKAN JALAN PERKERASAN LENTUR PADA LAPIS PERMUKAAN JALAN GOMBONG - PURING MENGGUNAKAN METODE PAVEMENT CONDITIONAL INDEX (PCI) [FAKULTAS TEKNIK UNIVERSITAS MUHAMMADIYAH YOGYAKARTA]. https://repository.umy.ac.id/handle/123456789/28922
6. Asdin, A. (2023). ANALISIS KERUSAKAN PADA PERKERASAN JALAN MENGGUNAKAN METODE BINA MARGA DAN PCI (STUDI KASUS: JALAN RAYA GERUNG LEMBAR) [Undergraduate, Universitas_Muhammadiyah_Mataram]. https://repository.ummat.ac.id/7493/
7. Aziz, M. F. (2017). ANALISIS KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN MENGGUNAKAN METODE PEVEMENT CONDITION INDEX (PCI) (STUDI KASUS RUAS JALAN KABUPATEN SLEMAN YOGYAKARTA). https://repository.umy.ac.id/handle/123456789/10835
8. Darmawati, D. (2021). Analisa Kondisi Kerusakan Jalan Pada Lapis Permukaan Menggunakan Metode Pavement Condition Index (PCI) dan Metode Surface Distress Index (SDI) Studi Kasus: Jalan Pekanbaru-Taluk Kuantan [Other, Universitas Islam Riau]. https://repository.uir.ac.id/17915/
9. Dewi, S. (2017). ANALISIS KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN DENGAN METODE PAVEMENT CONDITION INDEX (PCI). https://repository.umy.ac.id/handle/123456789/11132
10. Dicky, R. F. (2022). Menurut Metode Bina Marga dan Metode PCI (Pavement Condition Index) Jalan Raya Lintau—Payakumbuh [Other, UNIVERSITAS MUHAMMADIYAH SUMATERA BARAT]. https://eprints.umsb.ac.id/722/
11. Fajri, F. S. (2022). Evaluasi Kondisi Perkerasan Jalan Menurut Metode Bina Marga dan PCI (Pavement Condition Index) (Studi Kasus: Jalan Raya Batusangkar - Lintau Sta 28+000 Sampai 30+000) [Other, UNIVERSITAS MUHAMMADIYAH SUMATERA BARAT]. https://eprints.umsb.ac.id/783/
12. Harahap, R. H. (2017). ANALISIS KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN PERKERASAN LENTUR MENGGUNAKAN METODE PAVEMENT CONDITION INDEX [FT UMY]. https://repository.umy.ac.id/handle/123456789/11130
13. Hardiatman, D. (2016). ANALISIS KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN MENGGUNAKAN METODE PAVEMENT CONDITION INDEX (PCI) (Studi Kasus: Ruas Jalan Goa Selarong, Guwosari, Bantul Yogyakarta). https://repository.umy.ac.id/handle/123456789/7178
14. Kurniawan, R. (2015). ANALISA KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN MENGGUNAKAN METODE PAVEMENT CONDITION INDEX (PCI). https://repository.umy.ac.id/handle/123456789/7200
15. Lamadi, F. S. (2019). ANALISIS TINGKAT KERUSAKAN PADA LAPIS PERMUKAAN MENGGUNAKAN METODE PAVEMENT CONDITION INDEX (PCI). https://repository.umy.ac.id/handle/123456789/28860
16. Marampa, I. C. (2025). Analisis Kerusakan Jalan dengan Metode Pavement Condition Index (PCI) dan Strategi Penanganannya pada Ruas Jalan Puri Gading Kelurahan Jimbaran [Diploma, Politeknik Negeri Bali]. https://repository.pnb.ac.id/id/eprint/20187/
17. Pandiangan, frans J. (2025). Evaluasi Kerusakan Lapis Perkerasan Jalan Lentur Menggunakan Metode Pavement Condition Index (PCI) [Thesis, Universitas Medan Area]. https://repositori.uma.ac.id/handle/123456789/27977
18. Pramono, T. W. (2016). ANALISIS KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN PERKERASAN LENTUR MENGGUNAKAN METODE PAVEMENT CONDITION INDEX (Studi Kasus: Jalan Imogiri Timur,Bantul, Yogyakarta). https://repository.umy.ac.id/handle/123456789/4611
19. Prasdianto, D. A., & Palwa, S. A. (2024). EVALUASI NILAI PERKERASAN JALAN DENGAN METODE PCI (PAVEMENT CONDITION INDEX) DAN IRI (INTERNATIONAL ROUGHNESS INDEX) (Studi Kasus: Ruas Jalan Nasional Batas Kota Surakarta – Kartasura, KM 0+920 – KM 2+120) [Undergraduate, Universitas Islam Sultan Agung Semarang]. https://repository.unissula.ac.id/34415/
20. Purba, J. F. (2025). Evaluasi Kerusakan Lapis Perkerasan Lentur pada Jalan Panglima Denai, Kecamatan Medan Amplas Menggunakan Metode Pavement Condition Index (PCI) dan Metode Bina Marga [Thesis, Universitas Medan Area]. https://repositori.uma.ac.id/handle/123456789/28986
21. Purnomo, A. J. (2017). ANALISIS KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN MENGGUNAKAN METODE PEVEMENT CONDITION INDEX (PCI) (STUDI KASUS RUAS JALAN PIYUNGAN PRAMBANAN SRIMARTANI PIYUNGAN BANTUL DAERAH ISTIMEWA YOGYAKARTA). https://repository.umy.ac.id/handle/123456789/10910
22. Revi, S. (2024). Analisis Kerusakan Jalan dengan Metode Pavement Condition Index (PCI) dan Metode Surface Distress Index (SDI) (Studi Kasus Jalan Padang Lua—Maninjau STA 08+000-10+000) [Other, Universitas Muhammadiyah Sumatera Barat]. https://eprints.umsb.ac.id/3442/
23. Silaban, M. P. (2023). Analisis Kerusakan Perkerasan Jalan Dengan Metode Pavement Condition Index (PCI) [Thesis, Universitas Medan Area]. https://repositori.uma.ac.id/handle/123456789/22195
24. Sinaga, D. (2024). Evaluasi Kerusakan Lapis Perkerasan Lentur Jalan Menggunakan Metode Pavement Condition Index (Pci) (Studi Kasus: Jalan Kapten Sumarsono) [UNIVERSITAS MEDAN AREA]. https://repositori.uma.ac.id/handle/123456789/25508
25. Siringoringo, J. A. S. (2024). Evaluasi Kerusakan Lapis Perkerasan Jalan Lentur Menggunakan Metode Pavement Condition Index (PCI) dan Metode Bina Marga [UNIVERSITAS MEDAN AREA]. https://repositori.uma.ac.id/handle/123456789/25506
26. Situmorang, P. G. (2025). Analisis Tingkat Kerusakan Perkerasan Lentur sebagai Dasar Penentuan Perbaikan dengan Metode Pavement Condition Index pada Jalan Dolok Sanggul Siborong Borong [Thesis, Universitas Medan Area]. https://repositori.uma.ac.id/handle/123456789/28978
27. Suci, R. A. I. (2026). EVALUASI TINGKAT KERUSAKAN JALAN PADA LAPIS PERKERASAN LENTUR MENGUNAKAN METODE PAVEMENT CONDITION INDEX (PCI) (Studi Kasus: Jalan Sedayu - Pajangan Bantul Yogyakarta) [Other, Institut Teknologi Nasional Yogyakarta]. https://repository.itny.ac.id
28. Sulkhan M. (2023). ANALISA KERUSAKAN PADA PERKERASAN LENTUR MENGGUNAKAN METODE PCI DAN BINA MARGA PADA RUAS JALAN GURU BANGKOL [Undergraduate, Universitas_Muhammadiyah_Mataram]. https://repository.ummat.ac.id/6453/
29. Syafrizal, M. H. (2025). ANALISIS KERUSAKAN JALAN PADA PERKERASAN LENTUR DI JALAN VETERAN PASAR 10 HELVETIA DENGAN MENGGUNAKAN METODE PCI (STUDI KASUS) [Thesis, umsu]. https://repository.umsu.ac.id/handle/123456789/27904
30. Tiara, Y. (2022). Evaluasi Kondisi Perkerasan Jalan Menurut Metode Bina Marga dan Metode Pavement Condition Index (PCI), Jalan Kapau, Kecamatan Tilatang Kamang, Provinsi Sumatera Barat [Other, UNIVERSITAS MUHAMMADIYAH SUMATERA BARAT]. https://eprints.umsb.ac.id/816/
31. Wendi, H. P. (2022). Tinjauan Kerusakan Jalan Dengan Menggunakan Metode Pavement Condition Index (PCI) Dan Metode Bina Marga (Studi Kasus Ruas Jalan Subarang Taram, Kabupaten Lima puluh Kota (Sta 0+000-Sta 1+000) [Other, UNIVERSITAS MUHAMMADIYAH SUMATERA BARAT]. https://eprints.umsb.ac.id/878/
32. Wulansari, H. A. (2025). Evaluasi Tingkat Kerusakan Jalan dengan Metode Pavement Condition Index Studi Kasus Ruas Jalan SP. Kayu Besar Kualanamu [Thesis, Universitas Medan Area]. https://repositori.uma.ac.id/handle/123456789/27976
33. YUNIAR, D. (2023). ANALISIS HUBUNGAN ANTARA NILAI PAVEMENT CONDITION INDEX (PCI) DAN SURFACE DISTRESS INDEX (SDI) TERHADAP KERUSAKAN JALAN PADA RUAS JALAN RAYA NAROGONG [S1, Universitas Mercu Buana Bekasi]. https://repository.mercubuana.ac.id/81301/
34. Yusuf, M. A. (2018). PENILIAN KONDISI KERUSAKAN JALAN PADA LAPIS PERMUKAAN MENGGUNAKAN METODE PAVEMENT CONDITION INDEX (PCI). https://repository.umy.ac.id/handle/123456789/22536
35. Zean, A. (2024). Analisis Kerusakan Jalan Dengan Metode Pavement Condition Index (PCI) dan Metode Surface Distress Index (SDI) (Studi Kasus Jalan Silago Kecamatan IX Koto Kabupaten Dharmasraya STA 36+000—38+000) [Other, Universitas Muhammadiyah Sumatera Barat]. https://eprints.umsb.ac.id/3466/
