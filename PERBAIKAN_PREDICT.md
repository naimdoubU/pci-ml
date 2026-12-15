# Daftar Kerja Perbaikan `predict.ipynb`

Seluruh item di bawah ditujukan khusus untuk `predict.ipynb` tanpa mengubah modul `src/pci_ml/`.

## 1. Deteksi Otomatis Kolom Identitas (`id_cols`)

- [x] Deteksi otomatis semua kolom di luar `{AREA, PCI, *RAW_FEATURES}` sebagai `id_cols`, menggantikan daftar tetap `["ROAD_NAME", "ROAD_ID", "SEGMENT_ID"]`.
- [x] Gunakan `id_cols` pada pratinjau Stage 2, pratinjau Stage 3 (`preview_df`), dan tabel hasil Stage 4 (`results_df`) agar kolom identitas dengan nama bebas (mis. `NAMA_JALAN`, `KODE_RUAS`, `STA`) tetap ikut terbawa ke hasil ekspor.
- [x] Tangani kasus tanpa kolom identitas (`id_cols = []`) dan kasus jumlah kolom identitas lebih dari 3 agar pratinjau Stage 2 dan 3 tetap ringkas (tampilkan hingga 3 kolom identitas pertama pada pratinjau, sementara seluruh `id_cols` tetap disimpan pada `results_df`).

## 2. Alternatif Nama Kolom Kerusakan Berdasarkan Nomor ASTM D6433

- [x] Tambahkan pemetaan normalisasi nama kolom dari kode nomor ASTM D6433 (`1L` s.d. `19H`, dan `12` untuk `POLISH_AGG`) ke nama kolom baku `RAW_FEATURES` sebelum `validate_columns()`.
- [x] Dukung variasi penulisan umum (tidak peka huruf besar/kecil, opsional garis bawah seperti `1_L`, atau nol di depan seperti `01L`).
- [x] Tambahkan validasi konflik: lempar `ValueError` apabila nama baku dan alias nomor ASTM untuk kerusakan yang sama muncul bersamaan dalam satu berkas (mis. `GATOR_CRACK_L` dan `1L`).
- [x] Perbarui bagian `Format Berkas Masukan` di Cell 0 `predict.ipynb` untuk mendokumentasikan dukungan nama kolom kode nomor ASTM D6433 dan fleksibilitas kolom identitas.

### Referensi Pemetaan 19 Nomor Kerusakan ASTM D6433

| No | Kode Kerusakan Baku | Alias Nomor ASTM D6433 |
|:---:|---|---|
| 1 | `GATOR_CRACK` | `1L`, `1M`, `1H` |
| 2 | `BLEEDING` | `2L`, `2M`, `2H` |
| 3 | `BLOCK_CRACK` | `3L`, `3M`, `3H` |
| 4 | `BUMPS_SAGS` | `4L`, `4M`, `4H` |
| 5 | `CORRUGATION` | `5L`, `5M`, `5H` |
| 6 | `DEPRESSION` | `6L`, `6M`, `6H` |
| 7 | `EDGE_CRACK` | `7L`, `7M`, `7H` |
| 8 | `JOINT_REFL` | `8L`, `8M`, `8H` |
| 9 | `LANE_SHOULDER` | `9L`, `9M`, `9H` |
| 10 | `LT_CRACK` | `10L`, `10M`, `10H` |
| 11 | `PATCHING` | `11L`, `11M`, `11H` |
| 12 | `POLISH_AGG` | `12` (tanpa tingkatan keparahan) |
| 13 | `POTHOLES` | `13L`, `13M`, `13H` |
| 14 | `RAILROAD` | `14L`, `14M`, `14H` |
| 15 | `RUTTING` | `15L`, `15M`, `15H` |
| 16 | `SHOVING` | `16L`, `16M`, `16H` |
| 17 | `SLIPPAGE_CRACK` | `17L`, `17M`, `17H` |
| 18 | `SWELL` | `18L`, `18M`, `18H` |
| 19 | `RAVELING` | `19L`, `19M`, `19H` (Weathering dan Raveling digabung) |

> **Catatan:** Skema ditetapkan pada 19 jenis kerusakan sesuai praktik survei PCI di Indonesia (nomor 19 menggabungkan *Weathering* dan *Raveling* dengan tingkat keparahan `L`, `M`, `H`).

## 3. Verifikasi (Saat Eksekusi)

- [x] Uji berkas dengan kolom identitas kustom dan berkas tanpa kolom identitas.
- [x] Uji berkas dengan penamaan kode nomor ASTM (`1L`, `12`, `13M`, `17H`, dst.), campuran baku dan nomor ASTM, serta uji error konflik kolom ganda.
- [x] Pastikan hasil prediksi pada berkas berkode nomor ASTM identik (`max_diff = 0.0`) dengan berkas nama kolom baku.
