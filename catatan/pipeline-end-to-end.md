# Pipeline End-to-End: Repeated Stratified Group CV (80/20)

Dokumen ini menjelaskan cara menjalankan pipeline prediksi PCI dari **nol artefak** sampai evaluasi akhir dan interpretasi SHAP, memakai protokol **5-fold × 10-repeat stratified group cross-validation** dengan pengelompokan per `ROAD_ID`.

Dokumen pendamping:

- `catatan/audit-cv-vs-test.md` — temuan mengapa ranking CV dan test bisa berbeda.
- `catatan/rekomendasi-perbaikan.md` — keputusan desain dan kriteria penerimaan.
- `catatan/pipeline-notebook.md` — penjelasan naratif notebook (perhatikan banner protokol di bagian atas).

---

## 1. Batas lingkup dan prinsip

1. **Split tetap 80/20.** Tidak ada split 75/25. Parameter split tetap:
   ```python
   {"n_seed": 100, "test_size": 0.2, "share_tol": 0.01, "pci_min": 0}
   ```
   Tag split: `n100_t0.2_s0.01_p0`.
2. **Test holdout tidak boleh berubah.** Test berisi 238 baris / 7 jalan dan **hanya dipakai untuk evaluasi akhir**, bukan untuk tuning atau pemilihan model.
3. **Pemilihan model hanya dari CV.** Dasar: mean MAE per repeat. Model dalam 1-SE band dianggap seri; tie-break mean RMSE, lalu jumlah kemenangan repeat.
4. **Grouping per jalan.** Satu `ROAD_ID` tidak pernah muncul di train dan validasi pada fold yang sama.
5. **Artefak fold-level tidak disimpan.** Hanya OOF per repeat (30 CSV) + summary JSON. Fold JSON/CSV (150+150) dihapus untuk hemat I/O.

---

## 2. Persiapan

- Windows + PowerShell.
- `.venv` sudah `uv sync`.
- File data mentah: `datasets/pci-ml-26.xlsx`.
- Jalankan semua perintah dari root proyek `pci-ml`.

---

## 3. Reset (opsional)

```powershell
Remove-Item -Recurse -Force models, outputs, logs -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force datasets/pci-ml-26/n100_t0.2_s0.01_p0 -ErrorAction SilentlyContinue
```

> Jangan hapus `datasets/pci-ml-26.xlsx`.

---

## 4. 5 Steps Pipeline

### Step 1 — Split 80/20

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage split
```

- Jika split sudah ada → dipakai ulang (test holdout tidak berubah).
- Jika belum → dibuat dari data mentah (seed 39, 939 train / 238 test, 59 fitur).
- Verifikasi: `.venv\Scripts\python.exe -c "import json; m=json.load(open('datasets/pci-ml-26/n100_t0.2_s0.01_p0/meta.json')); print(m['seed'], m['n_train'], m['n_test'], len(m['features']))"` → `39 939 238 59`.

---

### Step 2 — Tuning Hyperparameter (dari nol artefak)

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage cv --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --mode tune-stratified --tune-iter 20
```

- Tuning sekali di fold repeat 1 (20 kandidat per model).
- Hasil disimpan ke `tuned_params.json` per model.
- ~10 menit (ANN paling lama). Tidak ada checkpoint per kandidat.

> Jika `*_eval.json` sudah ada (run sebelumnya), gunakan mode cepat:
> `.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage all --models rf,xgb,ann --repeats 10 --folds 5 --threads 1` (~7 menit, skip tuning).

---

### Step 3 — Repeated Stratified Group CV

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage cv --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --mode tune-stratified --tune-iter 20
```

- 5 fold × 10 repeat, stratified by PCI bins, grouped by `ROAD_ID` (seed 42).
- Output per model: 10 `oof_repeat_XX.csv`, `summary.json` (aggregate, repeats, per_bin, per_road, test), figur `0{3,4,5}_performa_repeated_cv_*.png`.
- Ranking: mean MAE ± SD, 1-SE band, tie-break RMSE → wins.

---

### Step 4 — Final Fit + Test Evaluation

```powershell
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage final --models rf,xgb,ann --threads 1
```

- Latih ulang tiap model pada **seluruh train**.
- Prediksi test → simpan `*_test_predictions.csv`.
- Tambah blok `test` ke `summary.json` (MAE, RMSE, R²).
- Model final: `pci-ml-26_rf.joblib`, `pci-ml-26_xgb.ubj`, `pci-ml-26_ann.pt`.

---

### Step 5 — All in One (Canonical Command)

```powershell
# Dari nol artefak (~16 menit)
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage all --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --mode tune-stratified --tune-iter 20 --log-level WARNING

# Eval JSON sudah ada (~7 menit)
.venv\Scripts\python.exe -m pci_ml.repeated_cv --stage all --models rf,xgb,ann --repeats 10 --folds 5 --threads 1
```

Jalankan Step 1–4 terpisah hanya jika butuh kontrol granular; Step 5 sudah cukup untuk kebanyakan kasus.

---

## 5. Notebook & Verifikasi

Buka `pci-ml-26.ipynb`, **Run All** (Cell 1 magic dilewati). Notebook membaca artefak, tidak training ulang:

- Cell 4/9/11: config, split, load `summary.json`
- Cell 13/15/17: status, metric line, hyperparameter table, figur per model
- Cell 19: ranking table + selection summary
- Cell 21: SHAP XGB (model terpilih)

Verifikasi cepat:

```powershell
.venv\Scripts\python.exe -c @"
import json
from pathlib import Path
base = Path('models/pci-ml-26_n100_t0.2_s0.01_p0/repeated_cv')
top = json.load(open(base/'summary.json', encoding='utf-8'))
state = json.load(open(base/'state.json', encoding='utf-8'))
print('status', top['status'], 'winner', top['winner'])
print('folds', state['completed_folds'], '/', state['total_folds'])
for m in ('rf', 'xgb', 'ann'):
    d = base/m
    print(m, 'oof', len(list(d.glob('oof_repeat_*.csv'))))
"@
```

Harapan: `status complete winner xgb`, `150/150`, tiap model 10 OOF, 3 test predictions, 3 figur CV.

---

## 6. Opsi CLI

| Opsi | Default | Keterangan |
|---|---|---|
| `--dataset` | `pci-ml-26.xlsx` | Nama file di `datasets/` |
| `--n-seed`, `--test-size`, `--share-tol`, `--pci-min` | 100, 0.2, 0.01, 0 | Parameter split; jangan ubah untuk protokol 80/20 |
| `--models` | `rf,xgb,ann` | Daftar model |
| `--folds` | 5 | Jumlah fold per repeat |
| `--repeats` | 10 | Jumlah repeat |
| `--seed` | 42 | Seed splitter & model |
| `--threads` | 1 | Thread RF/XGB/Torch |
| `--stage` | `all` | `split`, `cv`, `final`, `all` |
| `--mode` | `reuse` | `reuse` (pakai `*_eval.json`) atau `tune-stratified` (tuning dari nol) |
| `--tune-iter` | 20 | Jumlah kandidat saat `tune-stratified` |
| `--smoke` | mati | 1 model, 1 repeat, folder `repeated_cv_smoke` |
| `--log-level` | `WARNING` | Level logging |