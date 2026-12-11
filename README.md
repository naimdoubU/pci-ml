# Prediksi Pavement Condition Index (PCI) dengan Machine Learning

Repositori ini berisi pipeline machine learning berbasis data tabular untuk
memprediksi nilai Pavement Condition Index (PCI) per segmen jalan. Nilai PCI
pada dataset dihitung mengacu pada standar ASTM D6433, sedangkan pemodelan
memakai skema Repeated Stratified Group Cross-Validation berdasarkan ruas
jalan dan interpretasi SHAP untuk model terpilih. Model yang dievaluasi
adalah Random Forest (RF), XGBoost, dan Artificial Neural Network (ANN).

## Prasyarat dan Instalasi

Prasyarat meliputi **Python 3.12** (`3.12.16` pada `.python-version`) dan **uv** (`0.13.x`).

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Setelah shell dibuka ulang, dependensi proyek dipasang dari folder proyek:

    uv sync

Perintah pintasan pci-ml tersedia setelah uv sync selesai, karena
pyproject.toml mendaftarkan pci-ml sebagai entry point CLI. Bentuk panjang
uv run python -m pci_ml.repeated_cv selalu tersedia tanpa bergantung pada
entry point tersebut.

## Cara Menjalankan

### Entry Point 1: CLI

Pipeline lengkap (split, tuning, Repeated CV, final fit, perbandingan
model, dan SHAP) dijalankan dengan satu perintah:

    uv run pci-ml

CLI tidak menerima argumen tahap. Ia memeriksa artefak memakai
`manifest.json` dan fingerprint (`config_hash`, `PIPELINE_VERSION`,
`dataset_sha256`), lalu:

| Status | Perilaku |
|---|---|
| lengkap | Print "artefak sudah ada"; tidak ada stage dijalankan |
| sebagian | Jalankan hanya stage yang tidak lengkap |
| tidak ada | Jalankan end-to-end: split -> rf -> xgb -> ann -> compare -> shap |
| konfigurasi berubah | Sama seperti tidak ada artefak, plus artefak stale dibersihkan |

File `.pipeline.lock` mencegah dua proses CLI menulis artefak secara
bersamaan. Manifest ditulis terakhir setelah setiap stage, sehingga crash di
tengah stage akan terdeteksi lewat perbandingan hash pada run berikutnya.

Model yang diproses dipilih melalui `--models` (*default* `rf,xgb,ann`; dapat diisi satu model, misalnya `--models xgb`). Opsi pendukung lainnya mencakup `--dataset` (*default* `pci-ml-26.xlsx`), `--folds 5`, `--repeats 10`, `--seed 42`, `--threads 1`, `--tune-iter 20`, serta parameter *split* (`--n-seed`, `--test-size`, `--share-tol`, dan `--pci-min`). Nilai *default* seluruh opsi tercantum pada bagian Konfigurasi Utama di [`docs/pipeline.md`](docs/pipeline.md).

### Entry Point 2: Notebook

Berkas pci-ml-26.ipynb memuat pipeline dalam bentuk sel yang berurutan.
Notebook adalah entry sampingan untuk menghasilkan lampiran yang bisa
dicetak. Sel konfigurasi mengarahkan `PCI_ML_RUN_ROOT` ke
`notebook_output/`, lalu setiap sel tahap memanggil langsung `ensure_split`,
`run_model_stage`, `compare_stage`, dan `shap_stage` — fungsi yang sama
persis dengan yang dipakai CLI. Seluruh artefak notebook masuk ke
`notebook_output/` yang diabaikan git, sehingga tidak pernah menimpa
artefak CLI atau memicu `mismatch`. Dataset mentah tetap dibaca dari
`datasets/`. Restart kernel sebelum Run All agar root dibaca sejak import
pertama. Run All dari kondisi kosong menghasilkan artefak yang secara
numerik identik dengan `uv run pci-ml`.

## Struktur Proyek

    .
    ├── datasets/                  Data sumber dan hasil pembagian latih/uji
    │   ├── MASTER-PCI-ML26.xlsx   Workbook perhitungan PCI (7 sheet, berisi rumus)
    │   ├── pci-ml-26.xlsx         Ekspor sheet ML-Input (nilai statis, input pipeline)
    │   └── pci-ml-26/n100_t0.2_s0.01_p0/
    │       ├── train.csv          Data latih hasil pembagian 80/20
    │       ├── test.csv           Data uji hasil pembagian 80/20
    │       └── meta.json          Parameter dan metadata pembagian
    ├── docs/                      Dokumentasi teknis
    │   ├── dataset.md             Skema dataset dan perhitungan PCI
    │   ├── pipeline.md            Alur kerja pipeline ML dari input ke output
    │   └── results.md             Hasil eksperimen dan interpretasi SHAP
    ├── models/pci-ml-26_n100_t0.2_s0.01_p0/
    │   ├── pci-ml-26_rf.joblib    Model final RF
    │   ├── pci-ml-26_xgb.ubj      Model final XGBoost
    │   ├── pci-ml-26_ann.pt       Model final ANN
    │   └── repeated_cv/           Artefak Repeated CV, tuning, dan ringkasan
    ├── outputs/pci-ml-26_n100_t0.2_s0.01_p0/
    │   ├── manifest.json          Fingerprint + hash seluruh artefak
    │   ├── figures/               Grafik distribusi (01), performa CV (03-05), dan SHAP (06)
    │   ├── predictions/           Prediksi data uji per model (CSV)
    │   └── shap/                  Nilai dan peringkat SHAP (CSV dan JSON)
    ├── src/pci_ml/
    │   ├── repeated_cv.py         Fungsi tahap pipeline dan CLI
    │   ├── data.py                Pemuatan, pembersihan, density, rekayasa fitur
    │   ├── cv.py                  Pembuatan fold dan agregasi metrik CV
    │   ├── random_forest.py       Konstruksi, tuning, simpan/muat RF
    │   ├── xgboost.py             Konstruksi, tuning, simpan/muat XGBoost
    │   ├── ann.py                 Definisi, pelatihan, simpan/muat ANN
    │   ├── shap.py                Perhitungan dan penyimpanan nilai SHAP
    │   ├── plots.py               Grafik distribusi dan performa CV
    │   ├── paths.py               Konstruksi seluruh path artefak
    │   ├── ui.py                  Tabel HTML dan tampilan notebook
    │   └── roots.py               Pemisahan SOURCE_ROOT dan RUN_ROOT
    ├── pci-ml-26.ipynb            Notebook eksekusi pipeline per tahap
    ├── notebook_output/           RUN_ROOT pribadi notebook (diabaikan git)
    ├── pyproject.toml             Metadata proyek dan daftar dependensi
    ├── .python-version            Versi Python yang dipatok (3.12.16)
    └── uv.lock                    Resolusi dependensi terkunci

Folder datasets/, models/, dan outputs/ memakai nama yang dibentuk dari
nama berkas dataset dan parameter pembagian (tag n100_t0.2_s0.01_p0 pada
konfigurasi bawaan). Rincian pembentukan tag tercantum di docs/pipeline.md.


## Dokumentasi Lanjutan

- [Dokumentasi Dataset](docs/dataset.md): asal-usul data, perhitungan PCI
  menurut ASTM D6433, dan skema kolom berkas masukan.
- [Alur Kerja Pipeline](docs/pipeline.md): uraian tujuh tahap pipeline dari
  persiapan data sampai interpretasi SHAP, beserta katalog artefak.
- [Ringkasan Hasil Pipeline](docs/results.md): tabel metrik ketiga model,
  grafik Repeated CV, pemilihan model terbaik, dan penemuan utama SHAP.
