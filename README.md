# Prediksi Pavement Condition Index (PCI) dengan Machine Learning

Repositori ini berisi pipeline *machine learning* berbasis data tabular untuk
memprediksi nilai *Pavement Condition Index* (PCI) per segmen jalan. Nilai PCI
pada dataset dihitung mengacu pada standar ASTM D6433, sedangkan pemodelan
memakai skema *Repeated Stratified Group Cross-Validation* berdasarkan ruas
jalan dan interpretasi SHAP untuk model terpilih. Model yang dievaluasi
adalah *Random Forest* (RF), XGBoost, dan *Artificial Neural Network* (ANN).

## Demo Prediksi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/naimdoubU/pci-ml/blob/master/predict.ipynb)

Prediksi nilai PCI menggunakan model terlatih (`xgb`, `rf`, atau `ann`) dapat
dijalankan langsung di Google Colab melalui notebook `predict.ipynb`. Masukan
dapat berupa berkas `.xlsx`/`.csv` yang diunggah (mengikuti skema
`datasets/pci-ml-26.xlsx`), data *hold-out test*, atau data demo sintetis.

## Mereplikasi Penelitian

### Prasyarat dan Instalasi

Prasyarat untuk mereplikasi eksperimen secara lokal meliputi **uv** (`0.13.x`) dan **Python 3.12**.

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Setelah terminal ditutup dan dibuka ulang, dependensi proyek dipasang dari folder proyek:

    uv sync

### Entry Point 1: CLI

Pipeline lengkap (split, tuning, Repeated CV, final fit, perbandingan
model, dan SHAP) dijalankan dengan satu perintah:

    uv run pci-ml

Untuk memunculkan daftar argumen, jalankan `uv run pci-ml --help`\
Untuk meregenerasi ulang output, jalankan `uv run pci-ml --force`\
Untuk mengganti dataset, jalankan `uv run pci-ml --dataset <nama-file.xlsx>`

### Entry Point 2: Notebook `pci-ml.ipynb`

Notebook akan memuat outputs jika sudah ada. Jika output yang tersedia tidak ada/sesuai, maka notebook bisa menjalankan pipeline sesuai tahapannya.

Untuk menjalankan notebook, dapat menggunakan Jupyter Notebook atau VSCode dengan ekstensi Jupyter. Melakukan `Run All` pada notebook akan menjalankan `split`, `rf`, `xgb`, `ann`, `compare`, dan `shap` secara berurutan.

## Tag Konfigurasi

Seluruh artefak berada di bawah `outputs/<nama dataset>/<split_tag>/<cv_tag>/`:

- `split_tag` = `n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}`, bawaan
  `n100_t0.2_s0.01_p0`;
- `cv_tag` = `f{folds}_r{repeats}_s{seed}_ti{tune_iter}`, bawaan
  `f5_r10_s42_ti20`.

`config.json` mencatat nilai kedua tag beserta seluruh argumen yang dipakai.

## Struktur Proyek

    pci-ml
    ├── datasets/                  Data sumber (.xlsx)
    │   ├── MASTER-PCI-ML26.xlsx   Workbook perhitungan PCI (7 sheet, berisi rumus)
    │   ├── pci-ml-26.xlsx         Ekspor sheet ML-Input
    │   └── dataset-demo/          Data hold-out test, sintetis, dan template input
    ├── docs/                      Dokumentasi teknis
    │   ├── dataset.md             Skema dataset dan perhitungan PCI
    │   ├── pipeline.md            Alur kerja pipeline ML
    │   ├── results.md             Hasil eksperimen dan interpretasi SHAP
    ├── outputs/
    │   └── pci-ml-26/                     <nama dataset>
    │       └── n100_t0.2_s0.01_p0/        <split_tag>
    │           ├── split/                 Split dan plot distribusi
    │           └── f5_r10_s42_ti20/       <cv_tag>
    │               ├── config.json        Metadata konfigurasi run
    │               ├── folds.csv          Definisi fold semua repeat
    │               ├── summary.json       Peringkat model dan model terpilih
    │               ├── rf/                Outputs hasil tuning RF
    │               ├── xgb/               Outputs hasil tuning XGBoost
    │               ├── ann/               Outputs hasil tuning ANN
    │               └── shap/              Outputs hasil interpretasi SHAP
    ├── src/pci_ml/
    │   ├── repeated_cv.py         Fungsi tahap pipeline
    │   ├── data.py                Fungsi persiapan dan pengolahan data
    │   ├── cv.py                  Fungsi pembantu untuk fold dan CV
    │   ├── random_forest.py       Konstruksi, tuning, simpan/muat RF
    │   ├── xgboost.py             Konstruksi, tuning, simpan/muat XGB
    │   ├── ann.py                 Definisi, pelatihan, simpan/muat ANN
    │   ├── shap.py                Perhitungan nilai SHAP
    │   ├── plots.py               Grafik distribusi dan performa CV
    │   ├── paths.py               Fungsi path outputs
    │   └── ui.py                  Tabel HTML dan tampilan notebook
    ├── pci-ml.ipynb               Notebook eksekusi pipeline per tahap
    ├── predict.ipynb              Notebook demo prediksi PCI pada data baru
    ├── pyproject.toml             Metadata proyek dan daftar dependensi
    ├── .python-version            Versi Python yang dipatok (3.12.16)
    └── uv.lock                    Resolusi dependensi terkunci



## Dokumentasi Lanjutan

- [Dokumentasi Dataset](docs/dataset.md): asal-usul data, perhitungan PCI
  menurut ASTM D6433, dan skema kolom berkas masukan.
- [Alur Kerja Pipeline](docs/pipeline.md): uraian tujuh tahap pipeline dari
  persiapan data sampai interpretasi SHAP, katalog artefak, dan perilaku CLI.
- [Ringkasan Hasil Pipeline](docs/results.md): tabel metrik ketiga model,
  grafik Repeated CV, pemilihan model terbaik, dan penemuan utama SHAP.
- [Spesifikasi Model](docs/model-specifications.md): spesifikasi umum
  RF, XGBoost, dan ANN, ruang pencarian, kandidat yang dievaluasi, dan
  konfigurasi terpilih pada run bawaan.
