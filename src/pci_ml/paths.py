from pathlib import Path

from pci_ml.data import DataSplit
from pci_ml.roots import (
    RUN_DATA_DIR,
    RUN_MODELS_DIR,
    RUN_OUTPUTS_DIR,
    RUN_ROOT,
    SOURCE_DATA_DIR,
)

ROOT_DIR = RUN_ROOT
OUTPUTS_DIR = RUN_OUTPUTS_DIR
models_dir = RUN_MODELS_DIR

MODEL_SUFFIX = {"rf": ".joblib", "xgb": ".ubj", "ann": ".pt"}


def dataset_stem(filename):
    return Path(filename).stem


def source_dataset_path(filename):
    """Dataset mentah selalu dibaca dari SOURCE_ROOT, bukan RUN_ROOT."""
    return SOURCE_DATA_DIR / filename


def split_output_dir(filename, params):
    return RUN_DATA_DIR / dataset_stem(filename) / split_tag(params)


def split_tag(params):
    return DataSplit.make_tag(params)


def run_output_dir(filename, params):
    return OUTPUTS_DIR / f"{dataset_stem(filename)}_{split_tag(params)}"


def output_dir(kind, filename, params):
    return run_output_dir(filename, params) / kind


def figure_path(name, filename, params):
    return output_dir("figures", filename, params) / name


def manifest_path(filename, params):
    return run_output_dir(filename, params) / "manifest.json"


def pipeline_lock_path(filename, params):
    return run_output_dir(filename, params) / ".pipeline.lock"


def distribution_figure_path(filename, params):
    return figure_path("01_distribusi_jenis_kerusakan.png", filename, params)


def test_predictions_dir(filename, params):
    return output_dir("predictions", filename, params)


def test_predictions_path(model, filename, params):
    return test_predictions_dir(filename, params) / f"{dataset_stem(filename)}_{model}_test_predictions.csv"


def shap_output_dir(filename, params):
    return output_dir("shap", filename, params)


def model_dir(filename, params):
    stem = Path(filename).stem
    return models_dir / f"{stem}_{DataSplit.make_tag(params)}"


def model_path(model, filename, params):
    return model_dir(filename, params) / f"{Path(filename).stem}_{model}{MODEL_SUFFIX[model]}"


def repeated_cv_root(filename, params):
    return model_dir(filename, params) / "repeated_cv"


def repeated_cv_summary_path(filename, params):
    return repeated_cv_root(filename, params) / "summary.json"


def repeated_cv_folds_path(filename, params):
    return repeated_cv_root(filename, params) / "folds.csv"


def repeated_cv_model_dir(model, filename, params):
    return repeated_cv_root(filename, params) / model


def repeated_cv_model_summary_path(model, filename, params):
    return repeated_cv_model_dir(model, filename, params) / "summary.json"


def repeated_cv_repeats_path(model, filename, params):
    return repeated_cv_model_dir(model, filename, params) / "repeats.csv"


def repeated_cv_oof_path(model, repeat, filename, params):
    return repeated_cv_model_dir(model, filename, params) / f"oof_repeat_{repeat:02d}.csv"
