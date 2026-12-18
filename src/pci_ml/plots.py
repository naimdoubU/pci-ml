from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _finish_figure(fig, save_path, show):
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, facecolor="white")

    if show:
        plt.show()
    else:
        plt.close(fig)


# Plot distribusi kerusakan pada data train dan test
def plot_data_dist(train_df, test_df, features, save_path=None, show=False):
    sevs = ["L", "M", "H", "No Severity"]
    labels = ["Low (L)", "Medium (M)", "High (H)", "No Severity"]
    colors = ["#a1c9f4", "#6ca6cd", "#3b7ea1", sns.color_palette("pastel")[1]]
    cols = [c for c in features if not c.startswith("TOTAL_")]

    def get_pivot(df):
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

    fig_w = 14 / 2.54
    fig_h = 14.5 / 2.54

    sns.set_theme(style="whitegrid")
    with plt.rc_context({"hatch.linewidth": 0.6}):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        for df, shift, edge, hatch in [
            (train.loc[order], -0.205, "white", None),
            (test.loc[order], 0.205, "#444444", "///"),
        ]:
            left = 0
            for s, lbl, c in zip(sevs, labels, colors):
                ax.barh(
                    y + shift,
                    df[s],
                    0.38,
                    left=left,
                    color=c,
                    edgecolor=edge,
                    linewidth=0.45,
                    hatch=hatch,
                    label=lbl if shift < 0 else None,
                )
                left = left + df[s].values

        ax.set_ylim(len(order) - 0.5, -0.7)
        ax.set_yticks(
            y, order, rotation=40, ha="right", va="center", rotation_mode="anchor"
        )
        ax.tick_params(
            axis="y", labelsize=7.5, length=2.5, width=0.6, color="#666666", pad=2
        )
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
                mpatches.Patch(
                    facecolor="#d3d3d3", edgecolor="white", label="Train (Atas)"
                ),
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

    _finish_figure(fig, save_path, show)


def _prepare_repeats(repeats):
    repeats_df = pd.DataFrame(repeats).sort_values("repeat").reset_index(drop=True)
    if repeats_df.empty:
        raise ValueError("Tidak ada repeat untuk diplot")
    ordered = repeats_df.sort_values("mae").reset_index(drop=True)
    median_repeat = int(ordered.iloc[len(ordered) // 2]["repeat"])
    return repeats_df, median_repeat


# Plot bar chart MAE per repeat pada repeated stratified group CV
def plot_repeated_cv_mae(
    repeats, n_folds=5, model_name="Random Forest", save_path=None, show=False
):
    repeats_df, median_repeat = _prepare_repeats(repeats)
    mean_mae = float(repeats_df["mae"].mean())

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14 / 2.54, 9 / 2.54))

    x_repeat = np.arange(len(repeats_df))
    base_color = "#6ca6cd"
    median_color = "#1f4e79"
    median_pos = int(
        np.flatnonzero(repeats_df["repeat"].to_numpy() == median_repeat)[0]
    )
    bar_colors = [base_color] * len(repeats_df)
    bar_colors[median_pos] = median_color

    bars = ax.bar(
        x_repeat,
        repeats_df["mae"],
        color=bar_colors,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    mean_line = ax.axhline(
        mean_mae,
        color="#3b7ea1",
        linestyle="--",
        linewidth=1.4,
        label=f"Mean MAE = {mean_mae:.2f}",
        zorder=2,
    )

    bar_texts = ax.bar_label(
        bars,
        labels=[f"{v:.2f}" for v in repeats_df["mae"]],
        padding=2.5,
        fontsize=8,
        zorder=5,
    )
    for txt in bar_texts:
        txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])

    median_handle = mpatches.Patch(
        facecolor=median_color,
        edgecolor="white",
        label=f"Median repeat (Repeat {median_repeat})",
    )

    ax.set_xticks(x_repeat, repeats_df["repeat"].astype(int).astype(str))
    ax.tick_params(axis="both", labelsize=8.5)
    ax.set_ylim(0, max(repeats_df["mae"].max() * 1.38, 1.0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="-", linewidth=0.6, alpha=0.7)
    ax.set_xlabel("Repeat", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("MAE", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"{model_name} — MAE per Repeat ({len(repeats_df)} repeat × {n_folds} fold)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(
        handles=[mean_line, median_handle],
        loc="upper right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#cccccc",
    )

    fig.tight_layout(pad=0.6)
    _finish_figure(fig, save_path, show)


# Plot scatter prediksi OOF pada repeat dengan MAE median
def plot_repeated_cv_oof(
    actual,
    oof_by_repeat,
    fold_ids_by_repeat,
    repeats,
    model_name="Random Forest",
    save_path=None,
    show=False,
):
    actual = np.asarray(actual, dtype=float)
    repeats_df, median_repeat = _prepare_repeats(repeats)

    oof = np.asarray(oof_by_repeat[median_repeat - 1], dtype=float)
    fold_ids = np.asarray(fold_ids_by_repeat[median_repeat - 1])
    fold_order = [f"Fold {i}" for i in sorted(np.unique(fold_ids))]

    sns.set_theme(style="whitegrid")
    palette = sns.color_palette("deep", n_colors=max(3, len(fold_order)))
    fig, ax = plt.subplots(figsize=(14 / 2.54, 13.5 / 2.54))

    scatter = pd.DataFrame(
        {
            "actual": actual,
            "predicted": oof,
            "fold": [f"Fold {i}" for i in fold_ids],
        }
    )
    sns.scatterplot(
        data=scatter,
        x="actual",
        y="predicted",
        hue="fold",
        hue_order=fold_order,
        palette=palette,
        s=32,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.3,
        ax=ax,
    )

    high = max(actual.max(), oof.max()) * 1.05
    ax.plot(
        [0, high],
        [0, high],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Ideal (y = ŷ)",
    )

    row = repeats_df.loc[repeats_df["repeat"] == median_repeat].iloc[0]
    metric_text = (
        f"Repeat {median_repeat} (Median)\n"
        f"MAE  : {row['mae']:.3f}\n"
        f"RMSE : {row['rmse']:.3f}\n"
        f"R²   : {row['r2']:.3f}"
    )
    ax.text(
        0.03,
        0.97,
        metric_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#f2f2f2",
            edgecolor="#cccccc",
            alpha=0.95,
        ),
    )

    ax.set(xlim=(0, high), ylim=(0, high))
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(axis="both", labelsize=8.5)
    ax.set_xlabel("Nilai Aktual (y)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Nilai Prediksi OOF (ŷ)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"{model_name} — Prediksi OOF Repeat {median_repeat} (Median)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(
        loc="lower right",
        title=None,
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#cccccc",
    )

    fig.tight_layout(pad=0.6)
    _finish_figure(fig, save_path, show)


# Plot repeated stratified group CV: MAE per repeat + scatter OOF repeat median
def plot_repeated_cv(
    actual,
    oof_by_repeat,
    fold_ids_by_repeat,
    repeats,
    model_name="Random Forest",
    save_path_mae=None,
    save_path_oof=None,
    show=False,
):
    n_folds = len(np.unique(fold_ids_by_repeat[0]))
    plot_repeated_cv_mae(
        repeats,
        n_folds=n_folds,
        model_name=model_name,
        save_path=save_path_mae,
        show=show,
    )
    plot_repeated_cv_oof(
        actual,
        oof_by_repeat,
        fold_ids_by_repeat,
        repeats,
        model_name=model_name,
        save_path=save_path_oof,
        show=show,
    )
