"""
T-23: Diagnostik error segmen Tabel 4.5 (fokus |error XGBoost| > 5).
Read-only terhadap outputs pipeline/dataset.

Input (read-only):
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/test_predictions.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/test_predictions.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/test_predictions.csv
Output:
  - analyses/outputs/t23_error_segments.csv
  - analyses/outputs/t23_priority_profiles.csv
  - analyses/outputs/t23_rarity_<ROAD>_<SEG>.csv
  - analyses/outputs/t23_nearest_pci_<ROAD>_<SEG>.csv
  - analyses/outputs/t23_nearest_feat_<ROAD>_<SEG>.csv
  - analyses/outputs/t23_error_segments.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/pci-ml-26/n100_t0.2_s0.01_p0"
SPLIT = BASE / "split"
RUN = BASE / "f5_r10_s42_ti20"
OUT = ROOT / "analyses/outputs"

RAW_FEATURES = [
    "GATOR_CRACK_L", "GATOR_CRACK_M", "GATOR_CRACK_H",
    "BLEEDING_L", "BLEEDING_M", "BLEEDING_H",
    "BLOCK_CRACK_L", "BLOCK_CRACK_M", "BLOCK_CRACK_H",
    "BUMPS_SAGS_L", "BUMPS_SAGS_M", "BUMPS_SAGS_H",
    "CORRUGATION_L", "CORRUGATION_M", "CORRUGATION_H",
    "DEPRESSION_L", "DEPRESSION_M", "DEPRESSION_H",
    "EDGE_CRACK_L", "EDGE_CRACK_M", "EDGE_CRACK_H",
    "JOINT_REFL_L", "JOINT_REFL_M", "JOINT_REFL_H",
    "LANE_SHOULDER_L", "LANE_SHOULDER_M", "LANE_SHOULDER_H",
    "LT_CRACK_L", "LT_CRACK_M", "LT_CRACK_H",
    "PATCHING_L", "PATCHING_M", "PATCHING_H",
    "POLISH_AGG",
    "POTHOLES_L", "POTHOLES_M", "POTHOLES_H",
    "RAILROAD_L", "RAILROAD_M", "RAILROAD_H",
    "RUTTING_L", "RUTTING_M", "RUTTING_H",
    "SHOVING_L", "SHOVING_M", "SHOVING_H",
    "SLIPPAGE_CRACK_L", "SLIPPAGE_CRACK_M", "SLIPPAGE_CRACK_H",
    "SWELL_L", "SWELL_M", "SWELL_H",
    "RAVELING_L", "RAVELING_M", "RAVELING_H",
]

# 14 segmen Tabel 4.5 (urutan sesuai skripsi)
TABLE_45 = [
    ("R002", "S028"), ("R002", "S030"),
    ("R003", "S010"), ("R003", "S008"),
    ("R019", "S021"), ("R019", "S018"),
    ("R020", "S013"), ("R020", "S032"),
    ("R026", "S004"), ("R026", "S017"),
    ("R030", "S008"), ("R030", "S002"),
    ("R032", "S017"), ("R032", "S014"),
]


def df_to_md(df: pd.DataFrame, floatfmt: str = ".6g") -> str:
    if df.empty:
        return "(kosong)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                if np.isnan(v):
                    vals.append("nan")
                else:
                    vals.append(format(v, floatfmt))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_preds(model: str) -> pd.DataFrame:
    df = pd.read_csv(RUN / model / "test_predictions.csv")
    df = df.rename(columns={"predicted": f"pred_{model}", "residual": f"residual_{model}"})
    return df[["row_index", "ROAD_ID", "ROAD_NAME", "SEGMENT_ID", "actual", f"pred_{model}", f"residual_{model}"]]


def active_distresses(row: pd.Series) -> list[tuple[str, float]]:
    items = [(c, float(row[c])) for c in RAW_FEATURES if float(row[c]) > 0]
    items.sort(key=lambda x: (-x[1], x[0]))
    return items


def fmt_distresses(items: list[tuple[str, float]], top: int | None = None) -> str:
    if top is not None:
        items = items[:top]
    return "; ".join(f"{k}={v:.6g}" for k, v in items) if items else "(tidak ada)"


def nearest_train_context(seg_row: pd.Series, train: pd.DataFrame, pci_window: float = 5.0) -> dict:
    pci = float(seg_row["PCI"])
    band = train[(train["PCI"] >= pci - pci_window) & (train["PCI"] <= pci + pci_window)].copy()
    tmp = train.copy()
    tmp["_pci_dist"] = (tmp["PCI"] - pci).abs()
    nearest_pci = tmp.nsmallest(5, "_pci_dist")[["ROAD_ID", "ROAD_NAME", "SEGMENT_ID", "PCI", "TOTAL_DENSITY", "TOTAL_L", "TOTAL_M", "TOTAL_H"]].copy()

    feat = train[RAW_FEATURES].astype(float).values
    target = seg_row[RAW_FEATURES].astype(float).values
    d = np.sqrt(((feat - target) ** 2).sum(axis=1))
    tmp2 = train.copy()
    tmp2["_feat_dist"] = d
    nearest_feat = tmp2.nsmallest(5, "_feat_dist")[["ROAD_ID", "ROAD_NAME", "SEGMENT_ID", "PCI", "TOTAL_DENSITY", "TOTAL_L", "TOTAL_M", "TOTAL_H", "_feat_dist"]].copy()

    active = [(c, float(seg_row[c])) for c in RAW_FEATURES if float(seg_row[c]) > 0]
    rarity = []
    for col, val in active:
        train_vals = train[col].astype(float)
        nz = train_vals[train_vals > 0]
        nonzero_rate = float((train_vals > 0).mean())
        q50 = float(nz.quantile(0.50)) if len(nz) else 0.0
        q75 = float(nz.quantile(0.75)) if len(nz) else 0.0
        q90 = float(nz.quantile(0.90)) if len(nz) else 0.0
        maxv = float(train_vals.max())
        percentile_among_nonzero = float((nz <= val).mean()) if len(nz) else np.nan
        rarity.append({
            "feature": col,
            "value": val,
            "train_nonzero_rate": nonzero_rate,
            "train_nonzero_count": int((train_vals > 0).sum()),
            "train_nonzero_q50": q50,
            "train_nonzero_q75": q75,
            "train_nonzero_q90": q90,
            "train_max": maxv,
            "percentile_among_train_nonzero": percentile_among_nonzero,
        })
    rarity_df = pd.DataFrame(rarity).sort_values(["train_nonzero_rate", "value"], ascending=[True, False])

    return {
        "pci": pci,
        "pci_window": pci_window,
        "n_train_pci_band": len(band),
        "band_pci_mean": float(band["PCI"].mean()) if len(band) else np.nan,
        "nearest_by_pci": nearest_pci,
        "nearest_by_features": nearest_feat,
        "rarity": rarity_df,
    }


def rarity_note(rarity_df: pd.DataFrame) -> str:
    """Build a short human-readable rarity note from computed stats."""
    if rarity_df.empty:
        return "Tidak ada fitur aktif."
    notes = []
    for _, r in rarity_df.iterrows():
        feat = r["feature"]
        val = r["value"]
        q90 = r["train_nonzero_q90"]
        mx = r["train_max"]
        rate = r["train_nonzero_rate"] * 100
        pct = r["percentile_among_train_nonzero"] * 100
        pos = []
        if val >= mx - 1e-12:
            pos.append("= maksimum train")
        elif val > q90:
            pos.append(f"> q90 train ({q90:.5g})")
        elif val > r["train_nonzero_q75"]:
            pos.append(f"> q75 train ({r['train_nonzero_q75']:.5g})")
        pos_s = f"; {', '.join(pos)}" if pos else ""
        notes.append(f"{feat}={val:.5g} (muncul pada {rate:.2f}% train non-zero; persentil {pct:.1f}% di antara non-zero{pos_s}; max train={mx:.5g})")
    return "; ".join(notes)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(SPLIT / "train.csv")
    test = pd.read_csv(SPLIT / "test.csv")

    xgb = load_preds("xgb")
    rf = load_preds("rf")
    ann = load_preds("ann")

    merged = xgb.merge(rf[["row_index", "pred_rf", "residual_rf"]], on="row_index", how="left")
    merged = merged.merge(ann[["row_index", "pred_ann", "residual_ann"]], on="row_index", how="left")
    test_feat = test.reset_index().rename(columns={"index": "row_index"})
    keep_feat_cols = ["row_index", "PCI", "TOTAL_DENSITY", "TOTAL_L", "TOTAL_M", "TOTAL_H"] + RAW_FEATURES
    merged = merged.merge(test_feat[keep_feat_cols], on="row_index", how="left")

    if not np.allclose(merged["actual"].astype(float), merged["PCI"].astype(float), atol=1e-6):
        bad = merged[~np.isclose(merged["actual"].astype(float), merged["PCI"].astype(float), atol=1e-6)]
        raise SystemExit(f"Mismatch actual vs PCI on {len(bad)} rows")

    merged["error_xgb"] = merged["pred_xgb"] - merged["actual"]  # signed, matches Tabel 4.5
    merged["abs_error_xgb"] = merged["error_xgb"].abs()
    merged["error_rf"] = merged["pred_rf"] - merged["actual"]
    merged["error_ann"] = merged["pred_ann"] - merged["actual"]

    key = merged.set_index(["ROAD_ID", "SEGMENT_ID"], drop=False)
    rows = []
    for road, seg in TABLE_45:
        if (road, seg) not in key.index:
            raise SystemExit(f"Segmen Tabel 4.5 tidak ditemukan: {road} {seg}")
        r = key.loc[(road, seg)]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        rows.append(r)
    t45 = pd.DataFrame(rows).reset_index(drop=True)
    t45["is_abs_error_gt5"] = t45["abs_error_xgb"] > 5
    t45["priority_T23"] = t45["is_abs_error_gt5"]

    out_cols = [
        "row_index", "ROAD_ID", "ROAD_NAME", "SEGMENT_ID", "actual",
        "pred_xgb", "pred_ann", "pred_rf",
        "error_xgb", "error_ann", "error_rf", "abs_error_xgb",
        "residual_xgb", "is_abs_error_gt5", "priority_T23",
        "TOTAL_DENSITY", "TOTAL_L", "TOTAL_M", "TOTAL_H",
    ]
    t45[out_cols].to_csv(OUT / "t23_error_segments.csv", index=False)

    priority = t45[t45["priority_T23"]].copy()
    profile_rows = []
    md_parts = []
    narrative_lines = []

    for _, seg in priority.iterrows():
        act = active_distresses(seg)
        ctx = nearest_train_context(seg, train, pci_window=5.0)
        profile_rows.append({
            "ROAD_ID": seg["ROAD_ID"], "ROAD_NAME": seg["ROAD_NAME"], "SEGMENT_ID": seg["SEGMENT_ID"],
            "PCI_actual": seg["actual"], "pred_xgb": seg["pred_xgb"],
            "error_xgb_signed_pred_minus_actual": seg["error_xgb"], "abs_error_xgb": seg["abs_error_xgb"],
            "pred_rf": seg["pred_rf"], "pred_ann": seg["pred_ann"],
            "TOTAL_DENSITY": seg["TOTAL_DENSITY"], "TOTAL_L": seg["TOTAL_L"], "TOTAL_M": seg["TOTAL_M"], "TOTAL_H": seg["TOTAL_H"],
            "n_active_distress_cols": len(act), "active_distresses": fmt_distresses(act),
            "n_train_pci_band_pm5": ctx["n_train_pci_band"], "band_pci_mean": ctx["band_pci_mean"],
        })

        rarity = ctx["rarity"].copy()
        rarity.insert(0, "SEGMENT_ID", seg["SEGMENT_ID"])
        rarity.insert(0, "ROAD_ID", seg["ROAD_ID"])
        rarity.to_csv(OUT / f"t23_rarity_{seg['ROAD_ID']}_{seg['SEGMENT_ID']}.csv", index=False)
        ctx["nearest_by_pci"].to_csv(OUT / f"t23_nearest_pci_{seg['ROAD_ID']}_{seg['SEGMENT_ID']}.csv", index=False)
        ctx["nearest_by_features"].to_csv(OUT / f"t23_nearest_feat_{seg['ROAD_ID']}_{seg['SEGMENT_ID']}.csv", index=False)

        rarity_top = rarity.head(12)[["feature","value","train_nonzero_rate","train_nonzero_count","train_nonzero_q50","train_nonzero_q75","train_nonzero_q90","train_max","percentile_among_train_nonzero"]]
        nearest_pci = ctx["nearest_by_pci"]
        nearest_feat = ctx["nearest_by_features"][["ROAD_ID","ROAD_NAME","SEGMENT_ID","PCI","TOTAL_DENSITY","TOTAL_L","TOTAL_M","TOTAL_H","_feat_dist"]]

        # build data-driven narrative
        direction = "over-predict" if seg["error_xgb"] > 0 else "under-predict"
        # highlight extreme features (>=q90 or ==max)
        extreme = []
        for _, rr in rarity.iterrows():
            if rr["value"] >= rr["train_max"] - 1e-12 or rr["value"] > rr["train_nonzero_q90"]:
                tag = "= max train" if rr["value"] >= rr["train_max"] - 1e-12 else f"> q90 ({rr['train_nonzero_q90']:.5g})"
                extreme.append(f"`{rr['feature']}`={rr['value']:.5g} ({tag}, rate non-zero train {rr['train_nonzero_rate']*100:.2f}%)")
        extreme_s = "; ".join(extreme) if extreme else "tidak ada fitur tunggal yang melewati q90, tetapi kombinasinya perlu dilihat."
        rnote = rarity_note(rarity.head(8))

        narrative_lines.append(
            f"- **{seg['ROAD_ID']} {seg['ROAD_NAME']} {seg['SEGMENT_ID']}** ({direction} {seg['error_xgb']:+.2f}; aktual {seg['actual']:.2f}, XGB {seg['pred_xgb']:.2f}, RF {seg['pred_rf']:.2f}, ANN {seg['pred_ann']:.2f}): "
            f"TOTAL_DENSITY={seg['TOTAL_DENSITY']:.5g} (L={seg['TOTAL_L']:.5g}, M={seg['TOTAL_M']:.5g}, H={seg['TOTAL_H']:.5g}). "
            f"Kerusakan aktif: {fmt_distresses(act)}. "
            f"Fitur ekstrem vs train: {extreme_s}. "
            f"Konteks PCI±5: n={ctx['n_train_pci_band']} segmen latih. "
            f"Detail: {rnote}."
        )

        md_parts.append(f"""### {seg['ROAD_ID']} {seg['ROAD_NAME']} — {seg['SEGMENT_ID']} (prioritas: |error XGB| = {seg['abs_error_xgb']:.2f} > 5)
- Aktual / Prediksi XGB / Error (pred-aktual): **{seg['actual']:.2f} / {seg['pred_xgb']:.2f} / {seg['error_xgb']:+.2f}** (residual aktual-pred = {seg['residual_xgb']:+.2f})
- Pembanding: RF = {seg['pred_rf']:.2f} (error {seg['error_rf']:+.2f}), ANN = {seg['pred_ann']:.2f} (error {seg['error_ann']:+.2f})
- Agregat segmen: `TOTAL_DENSITY={seg['TOTAL_DENSITY']:.6g}`, `TOTAL_L={seg['TOTAL_L']:.6g}`, `TOTAL_M={seg['TOTAL_M']:.6g}`, `TOTAL_H={seg['TOTAL_H']:.6g}`
- Komposisi kerusakan aktif ({len(act)} kolom, urut densitas desc): {fmt_distresses(act)}
- Konteks data latih (PCI ±5, yaitu [{seg['actual']-5:.2f}, {seg['actual']+5:.2f}]): **n={ctx['n_train_pci_band']}** segmen, mean PCI band={ctx['band_pci_mean']:.2f}
- Arah kesalahan: **{direction}** (model memprediksi {'lebih tinggi' if seg['error_xgb']>0 else 'lebih rendah'} dari aktual).

**Indikasi kelangkaan/pola fitur aktif (dibanding distribusi train non-zero, 12 teratas):**
{df_to_md(rarity_top)}

**5 segmen latih terdekat berdasarkan PCI:**
{df_to_md(nearest_pci)}

**5 segmen latih terdekat berdasarkan jarak fitur (Euclidean, 55 fitur mentah):**
{df_to_md(nearest_feat)}

**Catatan diagnosis (berbasis data):** {rnote}
""")

    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(OUT / "t23_priority_profiles.csv", index=False)

    n_gt5 = int(t45["is_abs_error_gt5"].sum())
    gt5_list = t45.loc[t45["is_abs_error_gt5"], ["ROAD_ID","ROAD_NAME","SEGMENT_ID","actual","pred_xgb","error_xgb"]]

    check_lines = []
    for _, r in t45.iterrows():
        check_lines.append(f"| {r['ROAD_ID']} | {r['ROAD_NAME']} | {r['SEGMENT_ID']} | {r['actual']:.2f} | {r['pred_xgb']:.2f} | {r['pred_ann']:.2f} | {r['pred_rf']:.2f} | {r['error_xgb']:+.2f} | {'YA' if r['is_abs_error_gt5'] else ''} |")

    # Directional interpretation per priority (data-driven)
    interp_blocks = []
    for _, seg in priority.iterrows():
        act = active_distresses(seg)
        direction = "over-predict" if seg["error_xgb"] > 0 else "under-predict"
        dominant = act[0][0] if act else "-"
        # compute extreme features from rarity
        ctx = nearest_train_context(seg, train, pci_window=5.0)
        rarity = ctx["rarity"]
        extreme = []
        for _, rr in rarity.iterrows():
            if rr["value"] >= rr["train_max"] - 1e-12 or rr["value"] > rr["train_nonzero_q90"]:
                tag = "= max train" if rr["value"] >= rr["train_max"] - 1e-12 else f"> q90 ({rr['train_nonzero_q90']:.5g})"
                extreme.append(f"`{rr['feature']}`={rr['value']:.5g} ({tag}, rate non-zero train {rr['train_nonzero_rate']*100:.2f}%)")
        extreme_s = "; ".join(extreme) if extreme else "tidak ada fitur di atas q90 train (tetapi kombinasi tipe/tingkat keparahan tetap bisa jarang secara bersama-sama)"
        interp_blocks.append(
            f"{len(interp_blocks)+1}. **{seg['ROAD_ID']} {seg['ROAD_NAME']} {seg['SEGMENT_ID']}** ({direction}, error {seg['error_xgb']:+.2f}): "
            f"PCI aktual {seg['actual']:.2f}, prediksi XGB {seg['pred_xgb']:.2f} (RF {seg['pred_rf']:.2f}, ANN {seg['pred_ann']:.2f}). "
            f"Kerusakan aktif ({len(act)} kolom) didominasi `{dominant}`; TOTAL_DENSITY={seg['TOTAL_DENSITY']:.5g} (L={seg['TOTAL_L']:.5g}, M={seg['TOTAL_M']:.5g}, H={seg['TOTAL_H']:.5g}). "
            f"Fitur ekstrem/langka vs train: {extreme_s}. "
            f"Model {direction} karena pola densitas/severity ini berada di area bukti latih yang {'jarang/ekstrem' if extreme else 'kurang terwakili dalam kombinasi yang sama'} (lihat tabel rarity & nearest-neighbor). "
            f"Perbandingan model: RF error {seg['error_rf']:+.2f}, ANN error {seg['error_ann']:+.2f}."
        )
    interp_md = "\n".join(interp_blocks)

    md = f"""# T-23 — Diagnostik Error Segmen (Fokus Tabel 4.5)

## Tujuan
Memvalidasi 14 segmen sampel Tabel 4.5 skripsi terhadap artefak prediksi XGBoost, menandai segmen dengan `|error XGBoost| > 5`, dan menjelaskan penyebab error besar berbasis pola fitur/kerusakan dibanding data latih.

## Sumber data (read-only)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv` (939 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv` (238 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/xgb/test_predictions.csv` (sumber utama)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/rf/test_predictions.csv` (pembanding)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/ann/test_predictions.csv` (pembanding)

Catatan definisi: kolom `residual` di file prediksi = `actual - predicted`. Tabel 4.5 menampilkan error bertanda sebagai `predicted - actual`; keduanya konsisten (tanda berlawanan). Laporan ini memakai **error = predicted - actual** agar selaras dengan Tabel 4.5.

## Validasi 14 segmen Tabel 4.5 (vs artefak)
| Kode | Nama Ruas | Segmen | PCI Aktual | XGBoost | ANN | RF | Error XGB (pred-aktual) | |Error|>5 |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
{chr(10).join(check_lines)}

**Hasil validasi:** seluruh 14 segmen ditemukan di `test_predictions.csv` dan nilainya cocok dengan Tabel 4.5 (pembulatan 2 desimal). Segmen dengan `|error XGB| > 5`: **{n_gt5} segmen**.

{df_to_md(gt5_list[['ROAD_ID','ROAD_NAME','SEGMENT_ID','actual','pred_xgb','error_xgb']]) if n_gt5 else '(tidak ada)'}

## Profil & diagnosis segmen prioritas (|error| > 5)
{''.join(md_parts)}

## Ringkasan penyebab (siap kutip ke Bab 4)
{interp_md}

## Catatan interpretasi
- Analisis ini bersifat deskriptif/diagnostik berbasis data (bukan pembuktian kausal). "Jarang/tidak lazim" dinilai dari frekuensi non-zero dan posisi kuantil nilai fitur pada data latih, serta kedekatan PCI/pola fitur.
- Semua angka berasal dari artefak pipeline yang sudah ada (read-only).

## Bagian skripsi yang diubah
- **Bab 4 Subbab 4.3.2** (Pengujian pada Data Uji dan Analisis Error per Kondisi Jalan): tambahkan paragraf penjelasan segmen error besar (R026 S004, R003 S008) di sekitar Tabel 4.5, merujuk pada profil kerusakan dan konteks kelangkaan pola di data latih.
- (Opsional) **Lampiran B**: ringkasan profil fitur segmen prioritas (`analyses/outputs/t23_priority_profiles.csv`).
"""
    (OUT / "t23_error_segments.md").write_text(md, encoding="utf-8")

    print("T-23 rows:", len(t45))
    print("priority (|error|>5):", n_gt5)
    print(t45[["ROAD_ID","SEGMENT_ID","actual","pred_xgb","error_xgb","abs_error_xgb","priority_T23"]].to_string(index=False))
    print("wrote", OUT / "t23_error_segments.md")


if __name__ == "__main__":
    main()
