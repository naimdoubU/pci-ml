import base64
import html
from pathlib import Path

import pandas as pd
from IPython.display import HTML, display

TABLE_STYLE = (
    "font-size: 10px; border-collapse: collapse; width: 100%; table-layout: fixed;"
)
CELL_STYLE = "padding: 2px 3px; word-break: break-word;"


def _cell(tag, value, align, bold=False):
    text = html.escape(str(value))
    if bold:
        text = f"<strong>{text}</strong>"
    return f"<{tag} style='{CELL_STYLE} text-align: {align};'>{text}</{tag}>"


# Fungsi dasar formatting tabel
def format_table(headers, rows, aligns=None, center=False, bold_rows=None):
    aligns = (
        ["center"] * len(headers) if center else (aligns or ["left"] * len(headers))
    )
    bold_rows = set(bold_rows or [])

    head = "".join(_cell("th", h, a) for h, a in zip(headers, aligns))
    body = "".join(
        "<tr>"
        + "".join(_cell("td", v, a, i in bold_rows) for v, a in zip(row, aligns))
        + "</tr>"
        for i, row in enumerate(rows)
    )

    return (
        f"<table style='{TABLE_STYLE}'>"
        f"<thead><tr style='border-bottom: 2px solid #ddd;'>{head}</tr></thead>"
        f"<tbody>{body}</tbody>"
        "</table>"
    )


# Preview tabel dataset
def df_preview(df_input, n_rows=5, left_count=6, right_count=1):

    more_rows = len(df_input) > 2 * n_rows
    df_head = (
        pd.concat([df_input.head(n_rows), df_input.tail(n_rows)])
        if more_rows
        else df_input
    )

    if df_head.shape[1] > (left_count + right_count):
        left_cols = df_head.iloc[:, :left_count]
        right_cols = df_head.iloc[:, -right_count:]
        middle_col = pd.DataFrame({"…": "…"}, index=df_head.index)
        df_display = pd.concat([left_cols, middle_col, right_cols], axis=1)
    else:
        df_display = df_head

    headers = [str(name) for name in df_display.columns]
    rows = df_display.map(_format_cell).values.tolist()

    if more_rows:
        rows.insert(n_rows, ["..."] * len(headers))

    return format_table(headers, rows, center=True)


def _format_cell(value):
    if pd.isna(value):
        return "–"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def param_table(best_params, search_space, explanations):
    """Return an HTML table describing selected hyperparameters."""
    rows = []
    for key in search_space.keys():
        value = best_params[key]
        rows.append([key, "tanpa batas" if value is None else value, explanations[key]])

    return format_table(
        ["Hyperparameter", "Nilai", "Keterangan"],
        rows,
        aligns=["left", "center", "left"],
    )


# ---------------------------------------------------------------------------
# Tampilan repeated stratified group CV
# ---------------------------------------------------------------------------


def repeated_cv_metric_line(summary):
    """Satu baris ringkas metrik repeated CV untuk satu model."""
    agg = summary["aggregate"]
    return (
        f"CV MAE {agg['mae_mean']:.2f} ± "
        f"{agg['mae_sd']:.2f} | "
        f"RMSE {agg['rmse_mean']:.2f} | "
        f"R² {agg['r2_mean']:.3f}"
    )


def repeated_cv_comparison_table(ranked):
    """Tabel perbandingan model dari summary repeated CV."""
    rows = []
    for name, summary in ranked:
        agg = summary["aggregate"]
        test = summary["test"]
        repeats = summary["protocol"]["repeats"]
        rows.append(
            [
                summary["name"],
                f"{agg['mae_mean']:.2f} ± {agg['mae_sd']:.2f}",
                f"{agg['rmse_mean']:.2f}",
                f"{agg['r2_mean']:.3f}",
                f"{int(agg['wins'])}/{repeats}",
                f"{test['mae']:.2f}",
                f"{test['rmse']:.2f}",
                f"{test['r2']:.3f}",
            ]
        )

    return format_table(
        [
            "Model",
            "CV MAE",
            "CV RMSE",
            "CV R²",
            "Menang",
            "Test MAE",
            "Test RMSE",
            "Test R²",
        ],
        rows,
        aligns=[
            "left",
            "center",
            "center",
            "center",
            "center",
            "center",
            "center",
            "center",
        ],
        bold_rows=[0],
    )


def repeated_cv_selection_summary(ranked):
    _, best_summary = ranked[0]
    best_agg = best_summary["aggregate"]
    repeats = best_summary["protocol"]["repeats"]
    return (
        f"Model terbaik: {best_summary['name']} | CV MAE "
        f"{best_agg['mae_mean']:.2f} ± {best_agg['mae_sd']:.2f} | "
        f"menang {int(best_agg['wins'])}/{repeats} repeat"
    )


def _display_figure_pair(figure_mae, figure_oof, height=340):
    """Tampilkan dua plot bersampingan dengan tinggi yang sama."""
    images = "".join(
        f'<img src="data:image/png;base64,'
        f'{base64.b64encode(Path(path).read_bytes()).decode("ascii")}" '
        f'style="height: {height}px; width: auto; object-fit: contain;">'
        for path in (figure_mae, figure_oof)
    )
    display(
        HTML(
            f'<div style="display: flex; gap: 8px; align-items: flex-start;">'
            f"{images}</div>"
        )
    )


def show_model_stage(summary, explanations, root_dir, cached=False):
    """Tampilkan ringkasan lengkap satu stage model di notebook."""
    protocol = summary["protocol"]
    cache_note = " (cached)" if cached else ""
    print(
        f"{summary['name']} CV {protocol['repeats']}/{protocol['repeats']} repeat "
        f"{protocol['folds']}/{protocol['folds']} fold{cache_note}"
    )
    print(repeated_cv_metric_line(summary))
    display(HTML(param_table(summary["params"], summary["search_space"], explanations)))

    figure_mae = root_dir / summary["artifacts"]["figure_mae"]
    figure_oof = root_dir / summary["artifacts"]["figure_oof"]
    print(f"Artefak: {summary['artifacts']['summary']}")
    print(f"Gambar MAE: {summary['artifacts']['figure_mae']}")
    print(f"Gambar OOF: {summary['artifacts']['figure_oof']}")
    _display_figure_pair(figure_mae, figure_oof)
