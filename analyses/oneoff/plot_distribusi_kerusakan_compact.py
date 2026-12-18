"""
One-off: buat versi lebih ringkas (vertikal) dari 01_distribusi_jenis_kerusakan.png.
- Read-only dari artefak split.
- Output ke folder analyses/outputs (sampingan), tidak menyentuh pipeline utama.

Jalankan dari root:
  uv run python analyses/oneoff/plot_distribusi_kerusakan_compact.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "outputs/pci-ml-26/n100_t0.2_s0.01_p0/split"
OUT = ROOT / "analyses/outputs"
OUT.mkdir(parents=True, exist_ok=True)


def load_features() -> list[str]:
    meta = json.loads((SPLIT / "meta.json").read_text(encoding="utf-8"))
    return meta["features"]


def plot_data_dist_compact(train_df, test_df, features, save_path: Path) -> None:
    sevs = ["L", "M", "H", "No Severity"]
    labels = ["Low (L)", "Medium (M)", "High (H)", "No Severity"]
    colors = ["#a1c9f4", "#6ca6cd", "#3b7ea1", sns.color_palette("pastel")[1]]
    cols = [c for c in features if not c.startswith("TOTAL_")]

    def get_pivot(df: pd.DataFrame) -> pd.DataFrame:
        vals = (df[cols] > 0).sum()
        feat = vals.index.str.replace(r"_[LMH]$", "", regex=True)
        sev = vals.index.str.extract(r"_([LMH])$")[0].fillna("No Severity")
        return (
            vals.set_axis(pd.MultiIndex.from_arrays([feat, sev]))
            .unstack(fill_value=0)
            .reindex(columns=sevs, fill_value=0)
        )

    train, test = get_pivot(train_df), get_pivot(test_df)
    order = train.sum(axis=1).sort_values(ascending=False).index
    y = np.arange(len(order))

    # Lebih ringkas vertikal: tinggi figur diperkecil, jarak antar kategori dirapatkan.
    # Bar TIDAK dirampingkan (tetap seperti asli).
    fig_w = 14 / 2.54
    fig_h = 14.5 / 2.54  # was 19 cm (lebih ringkas)
    bar_h = 0.38         # sama dengan asli
    shift = 0.205        # sama dengan asli

    sns.set_theme(style="whitegrid")
    with plt.rc_context({"hatch.linewidth": 0.6}):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        for df, dy, edge, hatch in [
            (train.loc[order], -shift, "white", None),
            (test.loc[order], shift, "#444444", "///"),
        ]:
            left = np.zeros(len(order), dtype=float)
            for s, lbl, c in zip(sevs, labels, colors):
                vals = df[s].values.astype(float)
                ax.barh(
                    y + dy,
                    vals,
                    bar_h,
                    left=left,
                    color=c,
                    edgecolor=edge,
                    linewidth=0.45,
                    hatch=hatch,
                    label=lbl if dy < 0 else None,
                )
                left = left + vals

        ax.set_ylim(len(order) - 0.5, -0.7)
        ax.set_yticks(
            y, order, rotation=40, ha="right", va="center", rotation_mode="anchor"
        )
        ax.tick_params(axis="y", labelsize=7.5, length=2.5, width=0.6, color="#666666", pad=2)
        ax.tick_params(axis="x", labelsize=7.5)
        max_val = max(train.sum(axis=1).max(), test.sum(axis=1).max())
        ax.set_xlim(0, max_val * 1.07)
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.7)

        ax.set_xlabel("Jumlah Segmen", fontsize=8.8, fontweight="bold")
        ax.set_ylabel("Jenis Kerusakan", fontsize=8.8, fontweight="bold")
        ax.set_title(
            "Distribusi Jenis Kerusakan (Train vs Test)",
            fontsize=10,
            fontweight="bold",
            pad=6,
        )

        ax.legend(
            loc="lower right",
            handles=ax.get_legend_handles_labels()[0]
            + [
                mpatches.Patch(facecolor="#d3d3d3", edgecolor="white", label="Train (Atas)"),
                mpatches.Patch(
                    facecolor="#d3d3d3",
                    edgecolor="#444444",
                    hatch="///",
                    label="Test (Bawah)",
                ),
            ],
            fontsize=7.5,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="#cccccc",
            borderpad=0.4,
            labelspacing=0.35,
            handlelength=1.4,
        )

        fig.tight_layout(pad=0.35)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("saved:", save_path)
    print("size:", save_path.stat().st_size, "bytes")


def main() -> None:
    features = load_features()
    train = pd.read_csv(SPLIT / "train.csv")
    test = pd.read_csv(SPLIT / "test.csv")
    out = OUT / "01_distribusi_jenis_kerusakan_compact.png"
    plot_data_dist_compact(train, test, features, out)


if __name__ == "__main__":
    main()
