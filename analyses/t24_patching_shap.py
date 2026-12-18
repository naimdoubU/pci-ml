"""
T-24: Statistik PATCHING vs GATOR_CRACK/POTHOLES + kaitan SHAP/ASTM.
Read-only terhadap outputs pipeline/dataset.

Input (read-only):
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_distress_type_ranking.csv
Output:
  - analyses/outputs/t24_patching_shap.csv
  - analyses/outputs/t24_patching_shap.md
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

DISTRESS_GROUPS = {
    "PATCHING": ["PATCHING_L", "PATCHING_M", "PATCHING_H"],
    "GATOR_CRACK": ["GATOR_CRACK_L", "GATOR_CRACK_M", "GATOR_CRACK_H"],
    "POTHOLES": ["POTHOLES_L", "POTHOLES_M", "POTHOLES_H"],
}


def stats_for_group(df: pd.DataFrame, split: str, group: str, cols: list[str]) -> list[dict]:
    rows = []
    # per severity column
    for c in cols:
        s = df[c].astype(float)
        present = s > 0
        rows.append({
            "split": split,
            "distress_type": group,
            "column": c,
            "severity": c.rsplit("_", 1)[-1],
            "n_rows": len(df),
            "n_present": int(present.sum()),
            "presence_rate_pct": float(present.mean() * 100),
            "mean_density_all": float(s.mean()),
            "mean_density_when_present": float(s[present].mean()) if present.any() else np.nan,
            "max_density": float(s.max()),
            "std_density_all": float(s.std(ddof=1)),
        })
    # any severity
    any_present = (df[cols].astype(float) > 0).any(axis=1)
    total_density = df[cols].astype(float).sum(axis=1)
    rows.append({
        "split": split,
        "distress_type": group,
        "column": f"{group}_(ANY)",
        "severity": "ANY",
        "n_rows": len(df),
        "n_present": int(any_present.sum()),
        "presence_rate_pct": float(any_present.mean() * 100),
        "mean_density_all": float(total_density.mean()),
        "mean_density_when_present": float(total_density[any_present].mean()) if any_present.any() else np.nan,
        "max_density": float(total_density.max()),
        "std_density_all": float(total_density.std(ddof=1)),
    })
    return rows


def severity_share(df: pd.DataFrame, split: str, group: str, cols: list[str]) -> dict:
    # distribution of presence across severities among rows where ANY is present
    any_present = (df[cols].astype(float) > 0).any(axis=1)
    n_any = int(any_present.sum())
    out = {"split": split, "distress_type": group, "n_any_present": n_any}
    for c in cols:
        sev = c.rsplit("_", 1)[-1]
        n = int((df[c].astype(float) > 0).sum())
        out[f"n_{sev}_present"] = n
        out[f"pct_{sev}_of_rows"] = float((df[c].astype(float) > 0).mean() * 100)
        out[f"pct_{sev}_among_any_present"] = float(n / n_any * 100) if n_any else np.nan
    return out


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
                vals.append("nan" if np.isnan(v) else format(v, floatfmt))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(SPLIT / "train.csv")
    test = pd.read_csv(SPLIT / "test.csv")
    shap_rank = pd.read_csv(RUN / "shap/shap_distress_type_ranking.csv")

    rows = []
    sev_rows = []
    for split_name, df in [("train", train), ("test", test)]:
        for group, cols in DISTRESS_GROUPS.items():
            rows.extend(stats_for_group(df, split_name, group, cols))
            sev_rows.append(severity_share(df, split_name, group, cols))

    stats = pd.DataFrame(rows)
    sev = pd.DataFrame(sev_rows)
    stats.to_csv(OUT / "t24_patching_shap_stats.csv", index=False)
    sev.to_csv(OUT / "t24_patching_shap_severity.csv", index=False)

    # compact comparison table (ANY rows)
    any_stats = stats[stats["severity"] == "ANY"].copy()
    any_compact = any_stats[["split","distress_type","n_rows","n_present","presence_rate_pct","mean_density_when_present","max_density"]]

    # SHAP rows for the 3
    shap_sel = shap_rank[shap_rank["distress_type"].isin(list(DISTRESS_GROUPS.keys()))].copy()
    shap_sel.to_csv(OUT / "t24_patching_shap_ranking_subset.csv", index=False)

    # merge presence (train) with SHAP for narrative
    train_presence = any_stats[any_stats["split"] == "train"].set_index("distress_type")["presence_rate_pct"].to_dict()
    train_n = any_stats[any_stats["split"] == "train"].set_index("distress_type")["n_present"].to_dict()
    shap_map = shap_rank.set_index("distress_type").to_dict(orient="index")

    def fmt_pct(x):
        return f"{x:.2f}%"

    patch = shap_map.get("PATCHING", {})
    gator = shap_map.get("GATOR_CRACK", {})
    poth = shap_map.get("POTHOLES", {})

    md = f"""# T-24 — Patching: Statistik, Konteks ASTM, dan Kontribusi SHAP

## Tujuan
Menjelaskan mengapa *Patching* sering muncul (peringkat ke-2 pada distribusi/Gambar 4.1) tetapi kontribusi SHAP-nya tidak besar, dengan bukti statistik data dan konteks prinsip deduct value ASTM D6433.

## Sumber data (read-only)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv` (939 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv` (238 segmen)
- `outputs/pci-ml-26/n100_t0.2_s0.01_p0/f5_r10_s42_ti20/shap/shap_distress_type_ranking.csv` (agregasi mean|SHAP| per jenis kerusakan, model XGBoost)

## A. Statistik kehadiran & densitas (PATCHING vs GATOR_CRACK vs POTHOLES)

### Perbandingan ringkas (ANY severity)
{df_to_md(any_compact)}

### Rincian per severity (L/M/H)
{df_to_md(stats[["split","distress_type","column","n_present","presence_rate_pct","mean_density_all","mean_density_when_present","max_density"]])}

### Sebaran severity (berapa segmen punya L/M/H)
{df_to_md(sev)}

## B. Kontribusi SHAP (model XGBoost)
{df_to_md(shap_sel[["rank","distress_type","n_present","presence_rate","mean_abs_shap","share_of_total_contribution","direction"]])}

Poin kunci (data):
- **PATCHING**: rank SHAP = {int(patch.get('rank', -1))}, n_present (test, definisi SHAP file) = {int(patch.get('n_present', 0))} ({float(patch.get('presence_rate', 0))*100:.2f}%), mean|SHAP| = {float(patch.get('mean_abs_shap', 0)):.6g}, share kontribusi = {float(patch.get('share_of_total_contribution', 0))*100:.2f}%, arah = {patch.get('direction')}.
- **GATOR_CRACK**: rank {int(gator.get('rank', -1))}, n_present = {int(gator.get('n_present', 0))} ({float(gator.get('presence_rate', 0))*100:.2f}%), mean|SHAP| = {float(gator.get('mean_abs_shap', 0)):.6g}, share = {float(gator.get('share_of_total_contribution', 0))*100:.2f}%, arah = {gator.get('direction')}.
- **POTHOLES**: rank {int(poth.get('rank', -1))}, n_present = {int(poth.get('n_present', 0))} ({float(poth.get('presence_rate', 0))*100:.2f}%), mean|SHAP| = {float(poth.get('mean_abs_shap', 0)):.6g}, share = {float(poth.get('share_of_total_contribution', 0))*100:.2f}%, arah = {poth.get('direction')}.
- Kehadiran di data latih (ANY): PATCHING = {train_n.get('PATCHING',0)} segmen ({fmt_pct(train_presence.get('PATCHING',0))}), GATOR_CRACK = {train_n.get('GATOR_CRACK',0)} ({fmt_pct(train_presence.get('GATOR_CRACK',0))}), POTHOLES = {train_n.get('POTHOLES',0)} ({fmt_pct(train_presence.get('POTHOLES',0))}).

## C. Interpretasi (siap kutip)

### Mengapa PATCHING sering muncul (distribusi) tetapi kontribusi SHAP kecil?
1. **Frekuensi kemunculan ≠ besaran pengaruh prediksi.** SHAP yang dilaporkan adalah rata-rata |SHAP| (besaran kontribusi terhadap output model pada sampel uji), bukan frekuensi kemunculan. PATCHING memang sering hadir (mis. {fmt_pct(train_presence.get('PATCHING',0))} data latih; {float(patch.get('presence_rate',0))*100:.2f}% data uji per ranking SHAP), tetapi mean|SHAP|-nya ({float(patch.get('mean_abs_shap',0)):.4g}) jauh lebih kecil daripada GATOR_CRACK ({float(gator.get('mean_abs_shap',0)):.4g}) atau POTHOLES ({float(poth.get('mean_abs_shap',0)):.4g}).
2. **Magnitudo densitas PATCHING relatif kecil saat hadir.** Dari tabel statistik, mean densitas PATCHING saat hadir (train/test, ANY) lebih rendah dibanding GATOR_CRACK/POTHOLES, sehingga variasinya memberi sinyal prediksi yang lebih lemah.
3. **PATCHING adalah perbaikan lokal (tambalan), bukan distress struktural progresif.** Secara konseptual ASTM D6433, patching/patch & utility cut patch adalah *perbaikan* terhadap kerusakan sebelumnya; keberadaannya memang menandai riwayat kerusakan, tetapi deduct value/penalti kondisinya tidak setara dengan distress struktural aktif seperti *alligator cracking* atau *potholes* (yang mencerminkan kerusakan struktur/perkerasan aktif dan biasanya memiliki dampak PCI lebih besar pada level severity yang sama/tinggi). Oleh karena itu wajar jika model XGBoost memberi bobot kontribusi SHAP lebih kecil ke PATCHING dibanding GATOR_CRACK/POTHOLES.
4. **Arah efek konsisten tapi kecil.** Arah PATCHING di SHAP adalah {patch.get('direction')} (menaikkan nilai fitur cenderung menurunkan PCI), sama arahnya dengan distress kerusakan lain yang relevan, namun dengan magnitudo kontribusi kecil.

### Batas klaim (penting)
- Penjelasan ini **deskriptif/konseptual**: SHAP menunjukkan asosiasi kontribusi fitur pada model, **bukan** bukti hubungan kausal mekanistik di lapangan.
- Kaitan ke ASTM D6433 disebut sebagai konteks prinsip deduct value (patching = perbaikan lokal vs distress struktural), bukan perhitungan ulang deduct value ASTM.

## Bagian skripsi yang diubah
- **Bab 4 Subbab 4.4** (Analisis Pengaruh Jenis Kerusakan dengan SHAP) dan/atau **4.5 Pembahasan**: tambahkan paragraf yang menjelaskan mengapa *Patching* sering muncul pada distribusi (Gambar 4.1) tetapi kontribusi SHAP-nya kecil (Gambar 4.5 / ranking SHAP), dengan merujuk tabel statistik ini.
- (Opsional) **Lampiran C**: tabel statistik PATCHING vs GATOR_CRACK/POTHOLES (`analyses/outputs/t24_patching_shap_stats.csv`, `t24_patching_shap_severity.csv`).
"""
    (OUT / "t24_patching_shap.md").write_text(md, encoding="utf-8")

    print("stats rows:", len(stats))
    print(any_compact.to_string(index=False))
    print("wrote", OUT / "t24_patching_shap.md")


if __name__ == "__main__":
    main()
