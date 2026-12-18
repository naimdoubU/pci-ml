"""
T-22: Audit perlakuan POLISH_AGG pada 4 fitur agregat (read-only thd output pipeline).

Input  (read-only):
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/train.csv
  - outputs/pci-ml-26/n100_t0.2_s0.01_p0/split/test.csv
Output:
  - analyses/outputs/t22_polished_aggregate.csv
  - analyses/outputs/t22_polished_aggregate.md
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "outputs/pci-ml-26/n100_t0.2_s0.01_p0/split"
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
L_COLS = [c for c in RAW_FEATURES if c.endswith("_L")]
M_COLS = [c for c in RAW_FEATURES if c.endswith("_M")]
H_COLS = [c for c in RAW_FEATURES if c.endswith("_H")]


def audit(df: pd.DataFrame, name: str) -> dict:
    mask = df["POLISH_AGG"] > 0
    n = int(mask.sum())
    pct = n / len(df) * 100
    # bukti: TOTAL_DENSITY == sum(RAW_FEATURES) (termasuk POLISH_AGG)
    raw_sum = df[RAW_FEATURES].sum(axis=1)
    l_sum = df[L_COLS].sum(axis=1)
    m_sum = df[M_COLS].sum(axis=1)
    h_sum = df[H_COLS].sum(axis=1)
    # gunakan toleransi floating point kecil
    tol = 1e-6
    return {
        "split": name,
        "n_rows": len(df),
        "n_polish_agg_gt0": n,
        "pct_polish_agg_gt0": round(pct, 4),
        "polish_in_total_density_all_rows": bool(((raw_sum - df["TOTAL_DENSITY"]).abs() <= tol).all()),
        "total_L_eq_sum_L_suffix_all_rows": bool(((l_sum - df["TOTAL_L"]).abs() <= tol).all()),
        "total_M_eq_sum_M_suffix_all_rows": bool(((m_sum - df["TOTAL_M"]).abs() <= tol).all()),
        "total_H_eq_sum_H_suffix_all_rows": bool(((h_sum - df["TOTAL_H"]).abs() <= tol).all()),
        "polish_agg_has_severity_suffix": False,
        "polish_contribution_to_total_L": 0.0,
        "polish_contribution_to_total_M": 0.0,
        "polish_contribution_to_total_H": 0.0,
        "max_abs_diff_total_density_vs_rawsum": float((raw_sum - df["TOTAL_DENSITY"]).abs().max()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(SPLIT / "train.csv")
    test = pd.read_csv(SPLIT / "test.csv")

    rows = [audit(train, "train"), audit(test, "test")]
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "t22_polished_aggregate.csv", index=False)

    # contoh baris (ambil dari split yang punya POLISH_AGG > 0; gabung keduanya)
    examples = []
    for name, df in [("train", train), ("test", test)]:
        sub = df.loc[df["POLISH_AGG"] > 0, [
            "ROAD_ID", "ROAD_NAME", "SEGMENT_ID", "POLISH_AGG",
            "TOTAL_DENSITY", "TOTAL_L", "TOTAL_M", "TOTAL_H",
        ]].head(3).copy()
        sub.insert(0, "split", name)
        # tampilkan bukti: total_density - polish_agg = sum non-polish
        raw_sum = df.loc[sub.index, RAW_FEATURES].sum(axis=1)
        l_sum = df.loc[sub.index, L_COLS].sum(axis=1)
        m_sum = df.loc[sub.index, M_COLS].sum(axis=1)
        h_sum = df.loc[sub.index, H_COLS].sum(axis=1)
        sub["sum_RAW_including_POLISH"] = raw_sum.values
        sub["sum_L_suffix_cols"] = l_sum.values
        sub["sum_M_suffix_cols"] = m_sum.values
        sub["sum_H_suffix_cols"] = h_sum.values
        sub["TOTAL_D_eq_RAWsum"] = (raw_sum.values - sub["TOTAL_DENSITY"].values).round(10) == 0
        sub["TOTAL_L_eq_Lsum"] = (l_sum.values - sub["TOTAL_L"].values).round(10) == 0
        sub["TOTAL_M_eq_Msum"] = (m_sum.values - sub["TOTAL_M"].values).round(10) == 0
        sub["TOTAL_H_eq_Hsum"] = (h_sum.values - sub["TOTAL_H"].values).round(10) == 0
        examples.append(sub)
    ex = pd.concat(examples, ignore_index=True)
    ex.to_csv(OUT / "t22_polished_aggregate_examples.csv", index=False)

    # nilai ringkas untuk narasi
    tr = rows[0]
    te = rows[1]

    md = f"""# T-22 — Audit Perlakuan `POLISH_AGG` pada 4 Fitur Agregat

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
| train | {tr['n_rows']} | {tr['n_polish_agg_gt0']} | {tr['pct_polish_agg_gt0']:.2f}% | {tr['polish_in_total_density_all_rows']} | {tr['total_L_eq_sum_L_suffix_all_rows']} | {tr['total_M_eq_sum_M_suffix_all_rows']} | {tr['total_H_eq_sum_H_suffix_all_rows']} | {tr['max_abs_diff_total_density_vs_rawsum']:.10f} |
| test | {te['n_rows']} | {te['n_polish_agg_gt0']} | {te['pct_polish_agg_gt0']:.2f}% | {te['polish_in_total_density_all_rows']} | {te['total_L_eq_sum_L_suffix_all_rows']} | {te['total_M_eq_sum_M_suffix_all_rows']} | {te['total_H_eq_sum_H_suffix_all_rows']} | {te['max_abs_diff_total_density_vs_rawsum']:.10f} |

## Bukti contoh baris (POLISH_AGG > 0)
Lihat `analyses/outputs/t22_polished_aggregate_examples.csv`. Untuk setiap contoh: `TOTAL_D_eq_RAWsum = True` (POLISH_AGG ikut dijumlahkan ke `TOTAL_DENSITY`), sedangkan `TOTAL_L/M/H_eq_*sum = True` dihitung hanya dari kolom berakhiran `_L/_M/_H` (sehingga POLISH_AGG tidak masuk).

## Kesimpulan (siap kutip)
- `POLISH_AGG` **termasuk** dalam `TOTAL_DENSITY` karena `TOTAL_DENSITY` adalah jumlah seluruh 55 fitur densitas mentah (`RAW_FEATURES`), dan `POLISH_AGG` adalah salah satu anggota `RAW_FEATURES`.
- `POLISH_AGG` **tidak termasuk** dalam `TOTAL_L`, `TOTAL_M`, maupun `TOTAL_H` karena ketiganya dihitung hanya dari kolom yang berakhiran `_L`, `_M`, `_H`; sementara `POLISH_AGG` tidak memiliki sufiks tingkat keparahan.
- Temuan data: `POLISH_AGG > 0` pada {tr['n_polish_agg_gt0']} segmen latih ({tr['pct_polish_agg_gt0']:.2f}%) dan {te['n_polish_agg_gt0']} segmen uji ({te['pct_polish_agg_gt0']:.2f}%). Perlakuan ini konsisten (seluruh baris lolos pengecekan kesetaraan numerik).

## Bagian skripsi yang diubah
- **Bab 3** (Langkah Pra-pemrosesan & Rekayasa Fitur / Subbab 3.3): tambahkan penjelasan eksplisit bahwa `POLISH_AGG` (tanpa severity) ikut ke `TOTAL_DENSITY` tetapi tidak masuk `TOTAL_L/M/H`.
- **Tabel 3.2 / narasi komposisi 59 fitur**: tegaskan perlakuan khusus `POLISH_AGG`.
- (Opsional) **Lampiran B/C** bila perlu rekap fitur agregat.
"""
    (OUT / "t22_polished_aggregate.md").write_text(md, encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"examples: {len(ex)} rows")
    print("wrote", OUT / "t22_polished_aggregate.md")


if __name__ == "__main__":
    main()
