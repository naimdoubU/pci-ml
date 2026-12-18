# T-22 — Audit Perlakuan `POLISH_AGG` pada 4 Fitur Agregat

## Tujuan
Memeriksa apakah *Polished Aggregate* (`POLISH_AGG`) termasuk dalam perhitungan 4 fitur agregat, dan menjelaskan mekanismenya (karena `POLISH_AGG` tidak memiliki tingkat keparahan L/M/H).

## Sumber data (read-only)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv`
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv`
- Definisi fitur acuan: `src/pci_ml/data.py` (`RAW_FEATURES`, `ENGINEERED_FEATURES`, `engineer_features`)

## Definisi agregat (sesuai kode)
- `TOTAL_DENSITY = sum(semua fitur densitas di RAW_FEATURES)` (55 kolom, termasuk `POLISH_AGG`).
- `TOTAL_L/M/H = sum(kolom RAW_FEATURES yang berakhiran _L/_M/_H)`.
- `POLISH_AGG` adalah satu-satunya fitur distress tanpa sufiks severity (`_L/_M/_H`).

## Hasil audit
| Split | n segmen | n segmen `POLISH_AGG > 0` | % | `TOTAL_DENSITY == sum(RAW termasuk POLISH_AGG)` (semua baris) | `TOTAL_L == sum(*_L)` | `TOTAL_M == sum(*_M)` | `TOTAL_H == sum(*_H)` | Maks |TOTAL_DENSITY - sum(RAW)| |
|---|---:|---:|---:|:---:|:---:|:---:|:---:|---:|
| train | 939 | 256 | 27.26% | True | True | True | True | 0.0000001000 |
| test | 238 | 17 | 7.14% | True | True | True | True | 0.0000000941 |

## Bukti contoh baris (POLISH_AGG > 0)
Lihat `analyses/outputs/t22_polished_aggregate_examples.csv`. Untuk setiap contoh: `TOTAL_D_eq_RAWsum = True` (POLISH_AGG ikut dijumlahkan ke `TOTAL_DENSITY`), sedangkan `TOTAL_L/M/H_eq_*sum = True` dihitung hanya dari kolom berakhiran `_L/_M/_H` (sehingga POLISH_AGG tidak masuk).

## Kesimpulan (siap kutip)
- `POLISH_AGG` **termasuk** dalam `TOTAL_DENSITY` karena `TOTAL_DENSITY` adalah jumlah seluruh 55 fitur densitas mentah (`RAW_FEATURES`), dan `POLISH_AGG` adalah salah satu anggota `RAW_FEATURES`.
- `POLISH_AGG` **tidak termasuk** dalam `TOTAL_L`, `TOTAL_M`, maupun `TOTAL_H` karena ketiganya dihitung hanya dari kolom yang berakhiran `_L`, `_M`, `_H`; sementara `POLISH_AGG` tidak memiliki sufiks tingkat keparahan.
- Temuan data: `POLISH_AGG > 0` pada 256 segmen latih (27.26%) dan 17 segmen uji (7.14%). Perlakuan ini konsisten (seluruh baris lolos pengecekan kesetaraan numerik).

## Bagian skripsi yang diubah
- **Bab 3** (Langkah Pra-pemrosesan & Rekayasa Fitur / Subbab 3.3): tambahkan penjelasan eksplisit bahwa `POLISH_AGG` (tanpa severity) ikut ke `TOTAL_DENSITY` tetapi tidak masuk `TOTAL_L/M/H`.
- **Tabel 3.2 / narasi komposisi 59 fitur**: tegaskan perlakuan khusus `POLISH_AGG`.
- (Opsional) **Lampiran B/C** bila perlu rekap fitur agregat.
