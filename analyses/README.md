# Analyses (sampingan skripsi)

Folder ini berisi analisis **read-only** untuk mendukung revisi skripsi dosen pembimbing 2 (T-21 s.d. T-24).

## Prinsip
- Tidak mengubah/menimpa artefak pipeline (`outputs/`) maupun dataset (`datasets/`).
- Input dibaca dari artefak kanonik yang sudah ada.
- Output analisis ditulis ke `analyses/outputs/`.

## Artefak input (kanonik)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv`
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv`
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/test_predictions.csv`
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/test_predictions.csv` (pembanding T-23)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/test_predictions.csv` (pembanding T-23)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_distress_type_ranking.csv`

## Menjalankan
Dari root repo:

```powershell
uv run python analyses/t22_polished_aggregate.py
uv run python analyses/t23_error_segments.py
uv run python analyses/t24_patching_shap.py
```

## Output
- `outputs/t21_feature_engineering_notes.md` (ringkasan fakta T-21)
- `outputs/t22_polished_aggregate.csv/.md` (+ contoh)
- `outputs/t23_error_segments.csv/.md` (+ profil/rarity/nearest)
- `outputs/t24_patching_shap*.csv` + `outputs/t24_patching_shap.md`
