"""Standalone script to visualize Stratified Group K-Fold CV for all repeats.

Reads only from `models/` and `outputs/` (ignoring ML binary model files)
and writes PNG figures to `sampingan/figures/` by default.
"""

import argparse
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "figures"

BIN_LABELS = ["0–20", "20–40", "40–60", "60–80", "80–100", "100"]
BIN_COLORS = ["#8c2d04", "#d95f0e", "#fe9929", "#fed976", "#a1d99b", "#238b45"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualisasi Stratified Group K-Fold CV untuk semua repeat."
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Nama folder run di models/ dan outputs/ (default: deteksi otomatis).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Folder output gambar PNG (default: sampingan/figures).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolusi DPI gambar output (default: 300).",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Lewati pembuatan gambar gabungan semua repeat (grid 5x2).",
    )
    return parser.parse_args()


def detect_run_name(models_dir: Path, run_name: str | None) -> str:
    if run_name:
        return run_name
    candidates = sorted(
        p.parent.parent.name
        for p in models_dir.glob("*/repeated_cv/summary.json")
    )
    if not candidates:
        raise FileNotFoundError(
            f"Tidak ditemukan repeated_cv/summary.json di {models_dir}"
        )
    return candidates[0]


def load_base_samples(repeated_cv_dir: Path, winner: str | None) -> pd.DataFrame:
    candidates = []
    if winner:
        candidates.append(repeated_cv_dir / winner / "oof_repeat_01.csv")
    candidates.extend(sorted(repeated_cv_dir.glob("*/oof_repeat_01.csv")))

    oof_path = next((p for p in candidates if p.exists()), None)
    if oof_path is None:
        raise FileNotFoundError(
            f"Tidak ditemukan oof_repeat_01.csv di {repeated_cv_dir}"
        )

    df = pd.read_csv(oof_path, usecols=["row_index", "road_id", "actual"])
    return df.sort_values("row_index", kind="mergesort").reset_index(drop=True)


def load_holdout_info(
    outputs_run_dir: Path,
    dataset_stem: str,
    winner: str | None,
) -> tuple[int, int] | None:
    pred_dir = outputs_run_dir / "predictions"
    if not pred_dir.exists():
        return None

    candidates = []
    if winner:
        candidates.append(pred_dir / f"{dataset_stem}_{winner}_test_predictions.csv")
    candidates.extend(sorted(pred_dir.glob("*_test_predictions.csv")))

    pred_path = next((p for p in candidates if p.exists()), None)
    if pred_path is None:
        return None

    test_df = pd.read_csv(pred_path)
    road_col = "ROAD_ID" if "ROAD_ID" in test_df.columns else "road_id"
    n_test = len(test_df)
    n_test_roads = int(test_df[road_col].nunique()) if road_col in test_df.columns else 0
    return n_test, n_test_roads


def run_length_intervals(values) -> list[tuple[int, int, int]]:
    """Return list of (start, width, value) for contiguous equal values."""
    arr = np.asarray(values)
    n = len(arr)
    if n == 0:
        return []
    change_idx = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx, n]
    return [(int(s), int(e - s), int(arr[s])) for s, e in zip(starts, ends)]


def build_footnote(
    road_order: list[str],
    holdout_info: tuple[int, int] | None,
) -> str:
    n_roads = len(road_order)
    road_min = road_order[0]
    road_max = road_order[-1]
    base_note = (
        f"Catatan: Setiap ruas ({road_min}–{road_max}, {n_roads} ruas latih) "
        "masuk utuh ke tepat satu fold validasi"
    )
    if holdout_info is not None:
        n_test, n_test_roads = holdout_info
        if n_test_roads > 0:
            return f"{base_note}; {n_test_roads} ruas uji ({n_test} segmen) terpisah sebagai holdout."
        return f"{base_note}; {n_test} segmen uji terpisah sebagai holdout."
    return f"{base_note}."


def plot_single_repeat(
    df_sorted: pd.DataFrame,
    fold_series: pd.Series,
    road_intervals: list[tuple[int, int, int]],
    bin_intervals: list[tuple[int, int, int]],
    bin_counts: dict[int, int],
    n_roads: int,
    n_folds: int,
    repeat: int,
    n_repeats: int,
    seed: int,
    dataset_stem: str,
    footnote: str,
    out_path: Path,
    dpi: int,
) -> None:
    n_samples = len(df_sorted)
    val_color = plt.cm.coolwarm(0.857)
    train_color = plt.cm.coolwarm(0.143)
    paired_colors = [plt.cm.Paired(i % 12) for i in range(n_roads)]

    fig, ax = plt.subplots(figsize=(10.8, 5.0), facecolor="white")
    ax.set_facecolor("white")

    bar_h = 0.56
    half_h = bar_h / 2.0

    fold_arr = fold_series.to_numpy(dtype=int)
    for fold_idx in range(1, n_folds + 1):
        y = fold_idx - 1
        is_val = (fold_arr == fold_idx).astype(int)
        intervals = run_length_intervals(is_val)
        val_segs = [(s, w) for s, w, v in intervals if v == 1]
        trn_segs = [(s, w) for s, w, v in intervals if v == 0]
        ax.broken_barh(trn_segs, (y - half_h, bar_h), facecolors=train_color, edgecolors="none")
        ax.broken_barh(val_segs, (y - half_h, bar_h), facecolors=val_color, edgecolors="none")

    y_bin = n_folds
    for b_idx in range(len(BIN_LABELS)):
        segs = [(s, w) for s, w, v in bin_intervals if v == b_idx]
        if segs:
            ax.broken_barh(segs, (y_bin - half_h, bar_h), facecolors=BIN_COLORS[b_idx], edgecolors="none")

    y_grp = n_folds + 1
    for s, w, r_idx in road_intervals:
        ax.broken_barh(
            [(s, w)],
            (y_grp - half_h, bar_h),
            facecolors=paired_colors[r_idx],
            edgecolors="white",
            linewidth=0.45,
        )

    ax.set_xlim(0, n_samples)
    ax.set_ylim(n_folds + 1.7, -0.7)
    ax.set_xticks(list(range(0, n_samples, 100)))
    ax.set_yticks(list(range(n_folds + 2)))
    ax.set_yticklabels(
        [f"Fold {i}" for i in range(1, n_folds + 1)] + ["PCI bin\n(class)", "Road ID\n(group)"],
        fontsize=10,
    )
    ax.tick_params(axis="x", labelsize=10)
    ax.set_ylabel("CV Iteration", fontsize=11, labelpad=8)
    ax.set_xlabel(
        f"Sample index ({n_samples} segmen latih, dikelompokkan per ruas & bin PCI)",
        fontsize=10.5,
        labelpad=8,
    )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.9)

    ax.set_title(
        f"Stratified Group K-Fold CV ({n_folds}-Fold, Repeat {repeat} dari {n_repeats})",
        fontsize=14,
        fontweight="bold",
        pad=24,
    )
    ax.text(
        0.5,
        1.03,
        f"Dataset {dataset_stem}  |  {n_samples} segmen latih  |  {n_roads} ruas jalan (group)  |  {len(BIN_LABELS)} bin PCI (class)  |  Seed {seed}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#444444",
    )

    cv_handles = [
        mpatches.Patch(facecolor=val_color, label="Validation set"),
        mpatches.Patch(facecolor=train_color, label="Training set"),
    ]
    leg1 = ax.legend(
        handles=cv_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        edgecolor="#cccccc",
        fontsize=9.5,
        borderaxespad=0.0,
    )
    ax.add_artist(leg1)

    bin_handles = [
        mpatches.Patch(facecolor=BIN_COLORS[i], label=f"{BIN_LABELS[i]} (n={bin_counts.get(i, 0)})")
        for i in range(len(BIN_LABELS))
    ]
    ax.legend(
        handles=bin_handles,
        title="PCI bin (class)",
        title_fontsize=9.5,
        loc="lower left",
        bbox_to_anchor=(1.02, 0.0),
        frameon=True,
        edgecolor="#cccccc",
        fontsize=9.0,
        borderaxespad=0.0,
    )

    fig.text(
        0.5,
        -0.02,
        footnote,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#555555",
    )

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_all_repeats_grid(
    df_sorted: pd.DataFrame,
    repeat_fold_maps: dict[int, pd.Series],
    road_intervals: list[tuple[int, int, int]],
    bin_intervals: list[tuple[int, int, int]],
    n_roads: int,
    n_folds: int,
    repeats: list[int],
    seed: int,
    dataset_stem: str,
    footnote: str,
    out_path: Path,
    dpi: int,
) -> None:
    n_samples = len(df_sorted)
    n_panels = len(repeats)
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))

    val_color = plt.cm.coolwarm(0.857)
    train_color = plt.cm.coolwarm(0.143)
    paired_colors = [plt.cm.Paired(i % 12) for i in range(n_roads)]

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(14.5, 3.0 * nrows),
        facecolor="white",
        sharex=True,
        sharey=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    bar_h = 0.58
    half_h = bar_h / 2.0

    for idx, repeat in enumerate(repeats):
        ax = axes_flat[idx]
        ax.set_facecolor("white")
        fold_arr = repeat_fold_maps[repeat].to_numpy(dtype=int)

        for fold_idx in range(1, n_folds + 1):
            y = fold_idx - 1
            is_val = (fold_arr == fold_idx).astype(int)
            intervals = run_length_intervals(is_val)
            val_segs = [(s, w) for s, w, v in intervals if v == 1]
            trn_segs = [(s, w) for s, w, v in intervals if v == 0]
            ax.broken_barh(trn_segs, (y - half_h, bar_h), facecolors=train_color, edgecolors="none")
            ax.broken_barh(val_segs, (y - half_h, bar_h), facecolors=val_color, edgecolors="none")

        y_bin = n_folds
        for b_idx in range(len(BIN_LABELS)):
            segs = [(s, w) for s, w, v in bin_intervals if v == b_idx]
            if segs:
                ax.broken_barh(segs, (y_bin - half_h, bar_h), facecolors=BIN_COLORS[b_idx], edgecolors="none")

        y_grp = n_folds + 1
        for s, w, r_idx in road_intervals:
            ax.broken_barh(
                [(s, w)],
                (y_grp - half_h, bar_h),
                facecolors=paired_colors[r_idx],
                edgecolors="white",
                linewidth=0.35,
            )

        ax.set_xlim(0, n_samples)
        ax.set_ylim(n_folds + 1.65, -0.65)
        ax.set_yticks(list(range(n_folds + 2)))
        ax.set_yticklabels(
            [f"Fold {i}" for i in range(1, n_folds + 1)] + ["PCI bin", "Road ID"],
            fontsize=8.5,
        )
        ax.set_title(f"Repeat {repeat}", fontsize=10.5, fontweight="bold", pad=6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.8)

        row_idx = idx // ncols
        if row_idx == nrows - 1:
            ax.set_xticks(list(range(0, n_samples, 200)))
            ax.tick_params(axis="x", labelsize=8.5)
            ax.set_xlabel("Sample index", fontsize=9.5)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        f"Repeated Stratified Group K-Fold CV ({n_folds}-Fold × {len(repeats)} Repeat) — Dataset {dataset_stem}",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    shared_handles = [
        mpatches.Patch(facecolor=val_color, label="Validation set"),
        mpatches.Patch(facecolor=train_color, label="Training set"),
    ] + [
        mpatches.Patch(facecolor=BIN_COLORS[i], label=f"PCI {BIN_LABELS[i]}")
        for i in range(len(BIN_LABELS))
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(shared_handles),
        frameon=True,
        edgecolor="#cccccc",
        fontsize=8.5,
    )

    fig.text(
        0.5,
        0.005,
        f"Seed {seed} | {footnote}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#555555",
    )

    fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.925))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    run_name = detect_run_name(MODELS_DIR, args.run_name)

    repeated_cv_dir = MODELS_DIR / run_name / "repeated_cv"
    outputs_run_dir = OUTPUTS_DIR / run_name
    summary_path = repeated_cv_dir / "summary.json"
    folds_path = repeated_cv_dir / "folds.csv"

    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)

    protocol = summary["protocol"]
    bin_edges = protocol["bin_edges"]
    n_folds = int(protocol["folds"])
    n_repeats = int(protocol["repeats"])
    seed = int(protocol["seed"])
    dataset_stem = Path(summary.get("dataset", run_name)).stem
    winner = summary.get("winner")

    base_df = load_base_samples(repeated_cv_dir, winner)
    folds_df = pd.read_csv(folds_path)
    holdout_info = load_holdout_info(outputs_run_dir, dataset_stem, winner)

    base_df["bin"] = pd.cut(
        base_df["actual"],
        bins=bin_edges,
        labels=False,
        include_lowest=True,
    ).astype(int)

    road_order = base_df["road_id"].drop_duplicates().tolist()
    n_roads = len(road_order)
    base_df["road_rank"] = base_df["road_id"].map({r: i for i, r in enumerate(road_order)})

    df_sorted = base_df.sort_values(
        ["road_rank", "bin", "actual"],
        kind="mergesort",
    ).reset_index(drop=True)

    road_intervals = run_length_intervals(df_sorted["road_rank"].to_numpy())
    bin_intervals = run_length_intervals(df_sorted["bin"].to_numpy())
    bin_counts = df_sorted["bin"].value_counts().sort_index().to_dict()
    footnote = build_footnote(road_order, holdout_info)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    repeats = sorted(int(r) for r in folds_df["repeat"].unique())
    repeat_fold_maps: dict[int, pd.Series] = {}

    for repeat in repeats:
        r_df = folds_df[folds_df["repeat"] == repeat]
        assert r_df["road_id"].nunique() == len(r_df) == n_roads, (
            f"Repeat {repeat}: jumlah road tidak sesuai ({len(r_df)} vs {n_roads})"
        )
        road_to_fold = dict(zip(r_df["road_id"], r_df["fold"]))
        fold_series = df_sorted["road_id"].map(road_to_fold)
        assert fold_series.notna().all(), f"Repeat {repeat}: ada road tanpa fold"
        repeat_fold_maps[repeat] = fold_series.astype(int)

        out_path = out_dir / f"stratified_group_cv_repeat_{repeat:02d}.png"
        plot_single_repeat(
            df_sorted=df_sorted,
            fold_series=repeat_fold_maps[repeat],
            road_intervals=road_intervals,
            bin_intervals=bin_intervals,
            bin_counts=bin_counts,
            n_roads=n_roads,
            n_folds=n_folds,
            repeat=repeat,
            n_repeats=n_repeats,
            seed=seed,
            dataset_stem=dataset_stem,
            footnote=footnote,
            out_path=out_path,
            dpi=args.dpi,
        )
        print(f"Saved: {out_path}")

    if not args.no_grid:
        grid_path = out_dir / "stratified_group_cv_all_repeats.png"
        plot_all_repeats_grid(
            df_sorted=df_sorted,
            repeat_fold_maps=repeat_fold_maps,
            road_intervals=road_intervals,
            bin_intervals=bin_intervals,
            n_roads=n_roads,
            n_folds=n_folds,
            repeats=repeats,
            seed=seed,
            dataset_stem=dataset_stem,
            footnote=footnote,
            out_path=grid_path,
            dpi=args.dpi,
        )
        print(f"Saved: {grid_path}")


if __name__ == "__main__":
    main()
