from pathlib import Path

from pci_ml.data import DataSplit

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = ROOT_DIR / "outputs"
models_dir = ROOT_DIR / "models"

MODEL_SUFFIX = {"rf": ".joblib", "xgb": ".ubj", "ann": ".pt"}


def dataset_stem(filename):
    return Path(filename).stem


def split_tag(params):
    return DataSplit.make_tag(params)


def run_output_dir(filename, params):
    return OUTPUTS_DIR / f"{dataset_stem(filename)}_{split_tag(params)}"


def output_dir(kind, filename, params):
    return run_output_dir(filename, params) / kind


def figure_path(name, filename, params):
    return output_dir("figures", filename, params) / name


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


def repeated_cv_config_path(filename, params):
    return repeated_cv_root(filename, params) / "config.json"


def repeated_cv_state_path(filename, params):
    return repeated_cv_root(filename, params) / "state.json"


def repeated_cv_summary_path(filename, params):
    return repeated_cv_root(filename, params) / "summary.json"


def repeated_cv_folds_path(filename, params):
    return repeated_cv_root(filename, params) / "folds.csv"


def repeated_cv_model_dir(model, filename, params):
    return repeated_cv_root(filename, params) / model


def repeated_cv_model_folds_path(model, filename, params):
    return repeated_cv_model_dir(model, filename, params) / "folds.csv"


def repeated_cv_model_summary_path(model, filename, params):
    return repeated_cv_model_dir(model, filename, params) / "summary.json"


def repeated_cv_repeats_path(model, filename, params):
    return repeated_cv_model_dir(model, filename, params) / "repeats.csv"


def repeated_cv_oof_path(model, repeat, filename, params):
    return repeated_cv_model_dir(model, filename, params) / f"oof_repeat_{repeat:02d}.csv"
