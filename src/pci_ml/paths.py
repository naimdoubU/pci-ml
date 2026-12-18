"""Definisi path artefak.

Struktur:
    outputs/<dataset_stem>/<split_tag>/split/...
    outputs/<dataset_stem>/<split_tag>/<cv_tag>/<feature_set>/{rf,xgb,ann,shap}/...

Split bersifat superset kanonik (55 raw + 4 fitur rekayasa) dan dipakai bersama.
Skenario model (`baseline`/`engineered`) memilih subset fitur saat training/CV.

Semua fungsi menerima `config` (PipelineConfig) yang memiliki atribut
`dataset`, `split_tag`, `cv_tag`, dan `feature_set`.
"""

import json
from datetime import datetime
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2]
ROOT_DIR = SOURCE_ROOT
SOURCE_DATA_DIR = SOURCE_ROOT / "datasets"
OUTPUTS_DIR = SOURCE_ROOT / "outputs"

MODEL_SUFFIX = {"rf": ".joblib", "xgb": ".ubj", "ann": ".pt"}


def now_str():
    return datetime.now().strftime("%Y-%m-%d | %H:%M:%S")


def rel(path):
    return Path(path).relative_to(ROOT_DIR).as_posix()


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload, default=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=default)


def make_split_tag(n_seed, test_size, share_tol, pci_min):
    return f"n{n_seed}_t{test_size}_s{share_tol}_p{pci_min}"


def make_cv_tag(folds, repeats, seed, tune_iter):
    return f"f{folds}_r{repeats}_s{seed}_ti{tune_iter}"


def dataset_stem(filename):
    return Path(filename).stem


def source_dataset_path(filename):
    """Dataset mentah selalu dibaca dari datasets/."""
    return SOURCE_DATA_DIR / filename


def split_root_dir(config):
    return OUTPUTS_DIR / dataset_stem(config.dataset) / config.split_tag


def split_dir(config):
    return split_root_dir(config) / "split"


def distribution_figure_path(config):
    return split_dir(config) / "01_distribusi_jenis_kerusakan.png"


def cv_tag_dir(config):
    """Folder parent untuk satu konfigurasi CV (berisi subfolder per feature_set)."""
    return split_root_dir(config) / config.cv_tag


def cv_root_dir(config):
    return cv_tag_dir(config) / config.feature_set


def config_metadata_path(config):
    return cv_root_dir(config) / "config.json"


def pipeline_lock_path(config):
    return cv_root_dir(config) / ".pipeline.lock"


def repeated_cv_folds_path(config):
    return cv_root_dir(config) / "folds.csv"


def repeated_cv_summary_path(config):
    return cv_root_dir(config) / "summary.json"


def model_dir(model, config):
    return cv_root_dir(config) / model


def model_path(model, config):
    return model_dir(model, config) / f"{model}{MODEL_SUFFIX[model]}"


def test_predictions_path(model, config):
    return model_dir(model, config) / "test_predictions.csv"


def tuned_params_path(model, config):
    return model_dir(model, config) / "tuned_params.json"


def repeated_cv_model_summary_path(model, config):
    return model_dir(model, config) / "summary.json"


def repeated_cv_repeats_path(model, config):
    return model_dir(model, config) / "repeats.csv"


def repeated_cv_oof_path(model, repeat, config):
    return model_dir(model, config) / "oof" / f"repeat_{repeat:02d}.csv"


def model_figure_path(name, model, config):
    return model_dir(model, config) / name


def shap_output_dir(config):
    return cv_root_dir(config) / "shap"


def shap_figure_path(model_key, config):
    return shap_output_dir(config) / f"06_shap_distress_type_importance_{model_key}.png"
