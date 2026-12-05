# Prediksi Pavement Condition Index (PCI) Jalan dengan Machine Learning

Repositori ini berisi pipeline machine learning berbasis data tabular untuk
memprediksi nilai Pavement Condition Index (PCI) per segmen jalan. Nilai PCI
pada dataset dihitung mengacu pada standar ASTM D6433, sedangkan pemodelan
memakai skema Repeated Stratified Group Cross-Validation berdasarkan ruas
jalan dan interpretasi SHAP untuk model terpilih. Model yang dievaluasi
adalah Random Forest (RF), XGBoost, dan Artificial Neural Network (ANN).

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
    │   ├── figures/               Grafik distribusi, performa CV, dan SHAP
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
    │   └── ui.py                  Tabel HTML dan tampilan notebook
    ├── pci-ml-26.ipynb            Notebook eksekusi pipeline per tahap
    ├── pyproject.toml             Metadata proyek dan daftar dependensi
    ├── .python-version            Versi Python yang dipatok (3.12.16)
    └── uv.lock                    Resolusi dependensi terkunci

Folder datasets/, models/, dan outputs/ memakai nama yang dibentuk dari
nama berkas dataset dan parameter pembagian (tag n100_t0.2_s0.01_p0 pada
konfigurasi bawaan). Rincian pembentukan tag tercantum di docs/pipeline.md.

## Prasyarat dan Instalasi

Prasyarat berupa Python 3.12 dan manajer paket uv 0.13.x. Versi Python
yang dipatok pada berkas .python-version adalah 3.12.16.

Pemasangan uv pada Windows (PowerShell):

    powershell -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"

Pemasangan uv pada Linux:

    curl -LsSf https://astral.sh/uv/install.sh | sh

Setelah shell dibuka ulang, dependensi proyek dipasang dari folder proyek:

    uv sync

Perintah pintasan pci-ml tersedia setelah uv sync selesai, karena
pyproject.toml mendaftarkan pci-ml sebagai entry point CLI. Bentuk panjang
uv run python -m pci_ml.repeated_cv selalu tersedia tanpa bergantung pada
entry point tersebut.

## Cara Menjalankan

### Pintu Masuk 1 — CLI

Pipeline lengkap (split, tuning, Repeated CV, final fit, perbandingan
model, dan SHAP) dijalankan dengan satu perintah:

    uv run python -m pci_ml.repeated_cv --stage all

Bentuk pintasan berikut setara:

    uv run pci-ml --stage all

Opsi --stage menerima empat nilai:

| Nilai | Perilaku |
|---|---|
| --stage all (bawaan) | Seluruh tahap secara berurutan |
| --stage split | Hanya membuat atau memuat pembagian latih/uji |
| --stage models | Tuning, Repeated CV, final fit, dan perbandingan model |
| --stage shap | Hanya interpretasi SHAP untuk model terpilih |

Model yang diproses dipilih dengan --models (bawaan rf,xgb,ann; dapat
diisi satu model, misalnya --models xgb). Opsi pendukung lain adalah
--dataset (bawaan pci-ml-26.xlsx), --folds 5, --repeats 10, --seed 42,
--threads 1, --tune-iter 20, serta parameter split --n-seed, --test-size,
--share-tol, dan --pci-min. Nilai bawaan seluruh opsi tercantum pada
bagian Konfigurasi Utama di docs/pipeline.md.

### Pintu Masuk 2 — Notebook

Berkas pci-ml-26.ipynb memuat pipeline dalam bentuk sel yang berurutan.
Notebook dijalankan memakai fitur Run All dengan kernel dari lingkungan
proyek (Python 3.12). Setiap sel tahap memeriksa keberadaan artefak
hasilnya terlebih dahulu: artefak yang sudah ada dimuat dan ditampilkan,
sedangkan artefak yang belum ada dibuat oleh fungsi tahap yang sama persis
dengan yang dipakai CLI, lalu disimpan dan ditampilkan.

## Dokumentasi Lanjutan

- [Dokumentasi Dataset](docs/dataset.md) — asal-usul data, perhitungan PCI
  menurut ASTM D6433, dan skema kolom berkas masukan.
- [Alur Kerja Pipeline](docs/pipeline.md) — uraian tujuh tahap pipeline dari
  persiapan data sampai interpretasi SHAP, beserta katalog artefak.
- [Ringkasan Hasil Pipeline](docs/results.md) — tabel metrik ketiga model,
  grafik Repeated CV, pemilihan model terbaik, dan penemuan utama SHAP.
