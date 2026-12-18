"""Pipeline repeated stratified group CV untuk dataset PCI.

Fungsi stage di modul ini dipakai bersama oleh CLI dan notebook.

- CLI (`main`): bila seluruh artefak sudah lengkap, berhenti tanpa menjalankan
  stage. Bila sebagian artefak hilang, hanya stage yang belum lengkap yang
  dijalankan lewat `ensure_stage` (artefak hilirnya ikut diperbarui bila perlu).
  `--force` menimpa seluruh artefak konfigurasi tersebut dari awal.
- Notebook (`ensure_stage`): bila artefak sebuah stage sudah lengkap di disk
  maka hanya di-load, jika tidak stage dijalankan.

Konsistensi config antara CLI, notebook, dan output adalah tanggung jawab user.

    uv run pci-ml
    uv run pci-ml --force
    uv run python -m pci_ml.repeated_cv
"""

import argparse
import os
import shutil
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterSampler

from pci_ml.ann import best_ann_candidate, predict_ann, save_ann, train_ann
from pci_ml.cv import (
    DEFAULT_BIN_EDGES,
    aggregate_repeat_metrics,
    compute_wins,
    folds_to_dataframe,
    make_repeated_stratified_group_folds,
    per_bin_metrics,
    per_road_metrics,
    rank_models_repeated,
    score_prediction,
)
from pci_ml.data import (
    ENGINEERED_FEATURES,
    FEATURE_SET_CHOICES,
    FEATURE_SET_ENGINEERED,
    FEATURE_SET_LABELS,
    METADATA,
    PCI,
    RAW_FEATURES,
    ROAD_ID,
    DataSplit,
    model_feature_names,
    normalize_feature_set,
    prepare_data,
)
from pci_ml.paths import (
    config_metadata_path,
    cv_root_dir,
    cv_tag_dir,
    distribution_figure_path,
    make_cv_tag,
    make_split_tag,
    model_dir,
    model_figure_path,
    model_path,
    now_str,
    pipeline_lock_path,
    read_json,
    rel,
    repeated_cv_folds_path,
    repeated_cv_model_summary_path,
    repeated_cv_oof_path,
    repeated_cv_repeats_path,
    repeated_cv_summary_path,
    shap_output_dir,
    split_dir,
    test_predictions_path,
    tuned_params_path,
    write_json,
)
from pci_ml.plots import plot_data_dist, plot_repeated_cv
from pci_ml.random_forest import best_rf_candidate, make_rf, predict_rf, save_rf
from pci_ml.shap import (
    build_shap_values_table,
    distress_type_table,
    engineered_table,
    explain_model,
    save_shap_outputs,
    shap_artifact_paths,
)
from pci_ml.xgboost import best_xgb_candidate, make_xgb, predict_xgb, save_xgb

MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "ann": "ANN"}
MODEL_ORDER = ("rf", "xgb", "ann")
FIGURE_NAMES = {
    "rf": {
        "mae": "03a_mae_per_repeat_rf.png",
        "oof": "03b_prediksi_oof_rf.png",
    },
    "xgb": {
        "mae": "04a_mae_per_repeat_xgb.png",
        "oof": "04b_prediksi_oof_xgb.png",
    },
    "ann": {
        "mae": "05a_mae_per_repeat_ann.png",
        "oof": "05b_prediksi_oof_ann.png",
    },
}

DEFAULT_SEARCH_SPACES = {
    "rf": {
        "n_estimators": [300],
        "max_depth": [None, 20, 30],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf": [1, 2],
        "max_features": [0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
        "max_samples": [0.5, 0.6, 0.7, 0.8, 0.9],
    },
    "xgb": {
        "n_estimators": [300],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.4, 0.7, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
        "reg_lambda": [1, 3, 5],
    },
    "ann": {
        "hidden_layers": [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
        "activation": ["relu", "tanh"],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "learning_rate": [0.0005, 0.001, 0.003],
        "weight_decay": [0.0, 0.0001, 0.001],
        "batch_size": [32, 64],
    },
}

ANN_EPOCHS = 200
ANN_PATIENCE = 15

STAGE_ORDER = ("split", *MODEL_ORDER, "compare", "shap")

_FOLDS_CACHE = {}


def _tune_rf(candidates, features, target, groups, seed, tuning_folds):
    return best_rf_candidate(candidates, features, target, seed, tuning_folds)


def _tune_xgb(candidates, features, target, groups, seed, tuning_folds):
    return best_xgb_candidate(candidates, features, target, seed, tuning_folds)


def _tune_ann(candidates, features, target, groups, seed, tuning_folds):
    return best_ann_candidate(
        candidates,
        features,
        target,
        seed,
        tuning_folds,
        epochs=ANN_EPOCHS,
        patience=ANN_PATIENCE,
        groups=groups,
    )


def _fit_predict_sklearn(
    make_fn, predict_fn, params, x_train, y_train, x_valid, groups, model_seed, n_jobs
):
    estimator = make_fn(params, model_seed, n_jobs=n_jobs)
    estimator.fit(x_train, y_train)
    return estimator, predict_fn(estimator, x_valid)


def _fit_predict_ann(params, x_train, y_train, x_valid, groups, model_seed, n_jobs):
    estimator = train_ann(
        params,
        x_train,
        y_train,
        model_seed,
        epochs=ANN_EPOCHS,
        patience=ANN_PATIENCE,
        groups=groups,
    )
    return estimator, predict_ann(estimator, x_valid)


MODEL_SPECS = {
    "rf": {
        "tune": _tune_rf,
        "fit_predict": lambda params, x_tr, y_tr, x_va, groups, seed, n_jobs: (
            _fit_predict_sklearn(
                make_rf, predict_rf, params, x_tr, y_tr, x_va, groups, seed, n_jobs
            )
        ),
        "save": lambda estimator, config, features: save_rf(estimator, config),
    },
    "xgb": {
        "tune": _tune_xgb,
        "fit_predict": lambda params, x_tr, y_tr, x_va, groups, seed, n_jobs: (
            _fit_predict_sklearn(
                make_xgb, predict_xgb, params, x_tr, y_tr, x_va, groups, seed, n_jobs
            )
        ),
        "save": lambda estimator, config, features: save_xgb(estimator, config),
    },
    "ann": {
        "tune": _tune_ann,
        "fit_predict": _fit_predict_ann,
        "save": lambda estimator, config, features: save_ann(
            estimator, config, features=features
        ),
    },
}


class PipelineConfig:
    def __init__(
        self,
        dataset="pci-ml-26.xlsx",
        n_seed=100,
        test_size=0.2,
        share_tol=0.01,
        pci_min=0,
        folds=5,
        repeats=10,
        seed=42,
        tune_iter=20,
        threads=1,
        feature_set=FEATURE_SET_ENGINEERED,
    ):
        self.dataset = dataset
        self.n_seed = n_seed
        self.test_size = test_size
        self.share_tol = share_tol
        self.pci_min = pci_min
        self.folds = folds
        self.repeats = repeats
        self.seed = seed
        self.tune_iter = tune_iter
        self.threads = threads
        self.feature_set = normalize_feature_set(feature_set)

    @property
    def models(self):
        # Setiap run selalu mencakup semua model.
        return MODEL_ORDER

    @property
    def split_params(self):
        return {
            "n_seed": int(self.n_seed),
            "test_size": float(self.test_size),
            "share_tol": float(self.share_tol),
            "pci_min": int(self.pci_min),
        }

    @property
    def split_tag(self):
        return make_split_tag(
            int(self.n_seed),
            float(self.test_size),
            float(self.share_tol),
            int(self.pci_min),
        )

    @property
    def cv_tag(self):
        return make_cv_tag(
            int(self.folds),
            int(self.repeats),
            int(self.seed),
            int(self.tune_iter),
        )

    @property
    def model_features(self):
        return model_feature_names(self.feature_set)

    @property
    def feature_set_label(self):
        return FEATURE_SET_LABELS[self.feature_set]

    @property
    def tag(self):
        return f"{self.split_tag}/{self.cv_tag}/{self.feature_set}"


class ArtifactStatus:
    def __init__(self, status, pending):
        self.status = status  # busy | absent | partial | complete
        self.pending = pending


class PipelineBusyError(RuntimeError):
    """Dilempar bila lock pipeline masih ada (CLI/notebook lain berjalan)."""


def write_config_metadata(config):
    write_json(
        config_metadata_path(config),
        {
            "dataset": config.dataset,
            **config.split_params,
            "folds": config.folds,
            "repeats": config.repeats,
            "seed": config.seed,
            "tune_iter": config.tune_iter,
            "threads": config.threads,
            "feature_set": config.feature_set,
            "feature_set_label": config.feature_set_label,
            "n_model_features": len(config.model_features),
            "model_features": config.model_features,
            "raw_features": list(RAW_FEATURES),
            "engineered_features": list(ENGINEERED_FEATURES),
            "models": list(config.models),
            "split_tag": config.split_tag,
            "cv_tag": config.cv_tag,
            "written_at": now_str(),
        },
    )


def save_test_predictions(model, config, predictions, actual, road_info):
    path = test_predictions_path(model, config)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = road_info.copy()
    table.insert(0, "row_index", range(len(table)))
    table["actual"] = actual
    table["predicted"] = predictions
    table["residual"] = table["actual"] - table["predicted"]
    table.to_csv(path, index=False)
    return path


def load_repeated_cv_model_summary(model, config):
    path = repeated_cv_model_summary_path(model, config)
    if not path.exists():
        raise FileNotFoundError(
            f"Artefak repeated CV tidak ditemukan: {rel(path)}. "
            "Jalankan pipeline terlebih dahulu: uv run pci-ml"
        )
    return read_json(path)


def load_split(config):
    out_dir = split_dir(config)
    for name in ("train.csv", "test.csv", "meta.json"):
        if not (out_dir / name).exists():
            raise FileNotFoundError(
                f"Split tidak ditemukan: {rel(out_dir / name)}. "
                "Jalankan pipeline terlebih dahulu: uv run pci-ml"
            )
    train_df = pd.read_csv(out_dir / "train.csv")
    test_df = pd.read_csv(out_dir / "test.csv")
    meta = read_json(out_dir / "meta.json")
    return train_df, test_df, meta["features"], meta


def load_split_results(config):
    """Bentuk hasil split untuk jalur 'sudah lengkap' di notebook."""
    train_df, test_df, features, meta = load_split(config)
    return {
        "train": train_df,
        "test": test_df,
        "features": features,
        "seed": meta["seed"],
        "gap": meta["gap"],
        "summary": (
            f"Split sudah tersedia: {config.split_tag} (test holdout tidak diubah)"
        ),
    }


def ensure_split(config):
    """Membuat ulang split superset kanonik beserta figur distribusi (menimpa file lama)."""
    _FOLDS_CACHE.clear()
    start = time.perf_counter()
    df, features = prepare_data(config.dataset, feature_set=FEATURE_SET_ENGINEERED)
    result = DataSplit(df, features, config).run()

    train_df, test_df = result["train"], result["test"]
    plot_data_dist(
        train_df,
        test_df,
        features,
        save_path=distribution_figure_path(config),
        show=False,
    )

    # Verifikasi kontrak T-26 (split identik yang diharapkan).
    expected_seed, expected_train, expected_test = 39, 939, 238
    if int(result["seed"]) != expected_seed:
        raise RuntimeError(
            f"Seed split terpilih {result['seed']}, diharapkan {expected_seed} "
            f"untuk kontrak T-26 ({config.split_tag})."
        )
    if len(train_df) != expected_train or len(test_df) != expected_test:
        raise RuntimeError(
            f"Ukuran split {len(train_df)}/{len(test_df)} tidak sesuai "
            f"ekspektasi T-26 {expected_train}/{expected_test}."
        )

    print(
        f"[split] 80/20 train/test selesai ({time.perf_counter() - start:.1f}s) | "
        f"seed={result['seed']} train={len(train_df)} test={len(test_df)}"
    )
    return result


def tune_model(model, search_space, train_df, features, repeats, config):
    if model not in MODEL_SPECS:
        raise ValueError(f"Model tidak dikenal: {model}")
    torch.set_num_threads(1)

    tag_prefix = f"[{model}]".ljust(7)
    print(
        f"\r\033[K{tag_prefix} tuning {config.tune_iter} kandidat...",
        end="",
        flush=True,
    )

    train_features = train_df[features].to_numpy(dtype=float)
    train_pci = train_df[PCI].to_numpy(dtype=float)
    train_roads = train_df[ROAD_ID].to_numpy()
    tuning_folds = [
        (fold["train_idx"], fold["valid_idx"]) for fold in repeats[0]["folds"]
    ]
    candidates = list(
        ParameterSampler(
            search_space,
            n_iter=config.tune_iter,
            random_state=config.seed,
        )
    )

    best_mae, best_params, _ = MODEL_SPECS[model]["tune"](
        candidates,
        train_features,
        train_pci,
        train_roads,
        config.seed,
        tuning_folds,
    )

    tuned = {
        "model": model,
        "best_params": best_params,
        "best_mae": float(best_mae),
        "n_iter": len(candidates),
        "tuning_folds": "repeat_1",
        "tuned_at": now_str(),
    }
    write_json(tuned_params_path(model, config), tuned)
    return tuned


def fit_predict(model, params, x_train, y_train, x_valid, groups, model_seed, n_jobs):
    if model not in MODEL_SPECS:
        raise ValueError(f"Model tidak dikenal: {model}")
    start = time.perf_counter()
    estimator, predicted = MODEL_SPECS[model]["fit_predict"](
        params,
        x_train,
        y_train,
        x_valid,
        groups,
        model_seed,
        n_jobs,
    )
    return estimator, np.asarray(predicted, dtype=float), time.perf_counter() - start


def _get_repeated_folds(train_df, train_pci, train_roads, config):
    cache_key = (
        config.dataset,
        config.split_tag,
        config.folds,
        config.repeats,
        config.seed,
    )
    folds_path = repeated_cv_folds_path(config)
    repeats = _FOLDS_CACHE.get(cache_key)
    if repeats is None:
        repeats = make_repeated_stratified_group_folds(
            train_df,
            train_pci,
            train_roads,
            n_splits=config.folds,
            n_repeats=config.repeats,
            seed=config.seed,
            bin_edges=list(DEFAULT_BIN_EDGES),
        )
        _FOLDS_CACHE[cache_key] = repeats
        folds_df = folds_to_dataframe(
            repeats, train_pci, train_roads, list(DEFAULT_BIN_EDGES)
        )
        folds_df.to_csv(folds_path, index=False)
    elif not folds_path.exists():
        folds_df = folds_to_dataframe(
            repeats, train_pci, train_roads, list(DEFAULT_BIN_EDGES)
        )
        folds_df.to_csv(folds_path, index=False)
    return repeats


def prepare_repeated_folds(train_df, config):
    train_pci = train_df[PCI].to_numpy(dtype=float)
    train_roads = train_df[ROAD_ID].to_numpy()
    return _get_repeated_folds(train_df, train_pci, train_roads, config)


def summarize_group_rows(rows, key):
    if not rows:
        return {}
    frame = pd.DataFrame(rows)
    result = {}
    for name, group in frame.groupby(key):
        n = len(group)
        result[str(name)] = {
            "n": int(round(group["n"].mean())),
            "mae_mean": float(group["mae"].mean()),
            "mae_sd": float(group["mae"].std(ddof=1)) if n > 1 else 0.0,
            "rmse_mean": float(group["rmse"].mean()),
            "rmse_sd": float(group["rmse"].std(ddof=1)) if n > 1 else 0.0,
            "r2_mean": float(group["r2"].mean()),
            "r2_sd": float(group["r2"].std(ddof=1)) if n > 1 else 0.0,
        }
    return result


def run_repeated_cv(model, tuned, train_df, features, repeats, config):
    if model not in MODEL_NAMES:
        raise ValueError(
            f"Model tidak dikenal: {model}. Pilihan: {sorted(MODEL_NAMES)}"
        )

    torch.set_num_threads(1)
    folds_n, repeats_n = config.folds, config.repeats
    seed, tune_iter, threads = config.seed, config.tune_iter, config.threads
    tag_prefix = f"[{model}]".ljust(7)

    summary_path = repeated_cv_model_summary_path(model, config)
    figure_mae = model_figure_path(FIGURE_NAMES[model]["mae"], model, config)
    figure_oof = model_figure_path(FIGURE_NAMES[model]["oof"], model, config)

    train_features = train_df[features].to_numpy(dtype=float)
    train_pci = train_df[PCI].to_numpy(dtype=float)
    train_roads = train_df[ROAD_ID].to_numpy()

    model_out = model_dir(model, config)
    model_out.mkdir(parents=True, exist_ok=True)
    (model_out / "oof").mkdir(parents=True, exist_ok=True)

    search_space = DEFAULT_SEARCH_SPACES[model]
    best_params = tuned["best_params"]
    best_mae = tuned.get("best_mae")

    repeat_rows = []
    oof_vectors = []
    fold_vectors = []
    bin_rows = []
    road_rows = []

    for repeat in range(1, repeats_n + 1):
        fold_frames = []

        for fold in range(1, folds_n + 1):
            fold_data = repeats[repeat - 1]["folds"][fold - 1]
            train_idx = np.asarray(fold_data["train_idx"])
            valid_idx = np.asarray(fold_data["valid_idx"])
            model_seed = seed + (repeat - 1) * 100 + (fold - 1)

            estimator, predicted, _ = fit_predict(
                model,
                best_params,
                train_features[train_idx],
                train_pci[train_idx],
                train_features[valid_idx],
                train_roads[train_idx],
                model_seed,
                threads,
            )
            del estimator

            fold_frame = pd.DataFrame(
                {
                    "row_index": valid_idx,
                    "road_id": train_roads[valid_idx],
                    "actual": train_pci[valid_idx],
                    "predicted": predicted,
                    "residual": train_pci[valid_idx] - predicted,
                    "repeat": repeat,
                    "fold": fold,
                }
            )
            fold_frames.append(fold_frame)

            metrics_fold = score_prediction(train_pci[valid_idx], predicted)
            step = (repeat - 1) * folds_n + fold
            total_steps = repeats_n * folds_n
            print(
                f"\r\033[K{tag_prefix} tuning {tune_iter} kandidat -> "
                f"CV [{step}/{total_steps}] rep {repeat:02d}/{repeats_n} fold {fold}/{folds_n} | "
                f"last MAE {metrics_fold['mae']:.3f}",
                end="",
                flush=True,
            )

        oof = pd.concat(fold_frames, ignore_index=True)
        oof = oof.sort_values("row_index").reset_index(drop=True)
        if len(oof) != len(train_pci):
            raise RuntimeError(
                f"OOF {model} repeat {repeat} berjumlah {len(oof)}, "
                f"seharusnya {len(train_pci)}"
            )

        oof.to_csv(repeated_cv_oof_path(model, repeat, config), index=False)

        predicted = oof["predicted"].to_numpy(dtype=float)
        metrics = score_prediction(train_pci, predicted)
        repeat_rows.append(
            {
                "repeat": int(repeat),
                **{key: float(value) for key, value in metrics.items()},
            }
        )
        oof_vectors.append(predicted)
        fold_vectors.append(oof["fold"].to_numpy(dtype=int))

        for label, values in per_bin_metrics(train_pci, predicted).items():
            bin_rows.append({"repeat": repeat, "bin": label, **values})
        for road, values in per_road_metrics(train_pci, predicted, train_roads).items():
            road_rows.append({"repeat": repeat, "road": road, **values})

    repeats_df = pd.DataFrame(repeat_rows)
    repeats_df.to_csv(repeated_cv_repeats_path(model, config), index=False)
    aggregate = aggregate_repeat_metrics(repeats_df)
    aggregate["wins"] = 0

    summary = {
        "model": model,
        "name": MODEL_NAMES[model],
        "wins": 0,
        "feature_set": config.feature_set,
        "feature_set_label": config.feature_set_label,
        "n_features": len(features),
        "features": list(features),
        "protocol": {
            "folds": int(folds_n),
            "repeats": int(repeats_n),
            "seed": int(seed),
            "bin_edges": list(DEFAULT_BIN_EDGES),
        },
        "params": best_params,
        "search_space": search_space,
        "tuning_best_mae": best_mae,
        "aggregate": aggregate,
        "repeats": repeat_rows,
        "per_bin": summarize_group_rows(bin_rows, "bin"),
        "per_road": summarize_group_rows(road_rows, "road"),
        "artifacts": {
            "folds": rel(repeated_cv_folds_path(config)),
            "repeats": rel(repeated_cv_repeats_path(model, config)),
            "summary": rel(summary_path),
            "figure_mae": rel(figure_mae),
            "figure_oof": rel(figure_oof),
        },
    }

    plot_repeated_cv(
        train_pci,
        oof_vectors,
        fold_vectors,
        repeat_rows,
        model_name=MODEL_NAMES[model],
        save_path_mae=figure_mae,
        save_path_oof=figure_oof,
    )
    return summary


def fit_final_and_test(
    model,
    tuned,
    summary,
    train_df,
    test_df,
    features,
    config,
    show_summary=True,
    stage_start=None,
):
    torch.set_num_threads(1)
    if stage_start is None:
        stage_start = time.perf_counter()

    tag_prefix = f"[{model}]".ljust(7)
    summary_path = repeated_cv_model_summary_path(model, config)
    final_model = model_path(model, config)

    train_features = train_df[features].to_numpy(dtype=float)
    train_pci = train_df[PCI].to_numpy(dtype=float)
    test_features = test_df[features].to_numpy(dtype=float)
    test_pci = test_df[PCI].to_numpy(dtype=float)
    test_road_info = test_df[[ROAD_ID, *METADATA]].reset_index(drop=True)

    estimator, predicted, fit_seconds = fit_predict(
        model,
        tuned["best_params"],
        train_features,
        train_pci,
        test_features,
        None,
        config.seed,
        config.threads,
    )

    MODEL_SPECS[model]["save"](estimator, config, features)
    del estimator

    save_test_predictions(model, config, predicted, test_pci, test_road_info)
    test_score = score_prediction(test_pci, predicted)

    summary["test"] = {key: float(value) for key, value in test_score.items()}
    summary["final_model_path"] = rel(final_model)
    summary["final_fit_seconds"] = float(fit_seconds)
    write_json(summary_path, summary)

    elapsed = time.perf_counter() - stage_start
    aggregate = summary["aggregate"]
    if show_summary:
        print(
            f"\r\033[K{tag_prefix} CV MAE {aggregate['mae_mean']:.3f} ± {aggregate['mae_sd']:.3f} | "
            f"Test MAE {test_score['mae']:.3f} | RMSE {test_score['rmse']:.3f} | "
            f"R2 {test_score['r2']:.3f} ({elapsed:.1f}s)"
        )
    else:
        print(flush=True)
    return summary


def _select_model_features(config, split_features, train_df):
    features = config.model_features
    missing = [name for name in features if name not in train_df.columns]
    if missing:
        raise FileNotFoundError(
            "Split tidak memiliki fitur yang dibutuhkan untuk skenario "
            f"'{config.feature_set}': {missing[:5]}. "
            "Regenerasi split dengan skema baru: uv run pci-ml --feature-set engineered --force"
        )
    # Pastikan split adalah superset yang diharapkan.
    expected_superset = set(model_feature_names(FEATURE_SET_ENGINEERED))
    if not expected_superset.issubset(set(split_features)):
        raise FileNotFoundError(
            "Split lama/stale (bukan superset kanonik T-26). "
            "Bersihkan artefak lama lalu jalankan: uv run pci-ml --feature-set engineered --force"
        )
    return features


def run_model_stage(model, config, show_summary=True):
    if model not in MODEL_NAMES:
        raise ValueError(
            f"Model tidak dikenal: {model}. Pilihan: {sorted(MODEL_NAMES)}"
        )

    stage_start = time.perf_counter()
    train_df, test_df, split_features, _ = load_split(config)
    features = _select_model_features(config, split_features, train_df)
    repeats = prepare_repeated_folds(train_df, config)
    tuned = tune_model(
        model, DEFAULT_SEARCH_SPACES[model], train_df, features, repeats, config
    )
    summary = run_repeated_cv(model, tuned, train_df, features, repeats, config)
    return fit_final_and_test(
        model,
        tuned,
        summary,
        train_df,
        test_df,
        features,
        config,
        show_summary=show_summary,
        stage_start=stage_start,
    )


def compare_stage(config):
    models = config.models
    summaries = {
        model: load_repeated_cv_model_summary(model, config) for model in models
    }
    wins = compute_wins(summaries, MODEL_ORDER)
    ranked, se, band, tie_break = rank_models_repeated(
        summaries, MODEL_ORDER, wins=wins
    )

    for model, summary in summaries.items():
        summary["aggregate"]["wins"] = int(wins.get(model, 0))
        summary["wins"] = int(wins.get(model, 0))
        write_json(repeated_cv_model_summary_path(model, config), summary)

    protocol = summaries[ranked[0][0]]["protocol"]
    payload = {
        "dataset": config.dataset,
        "split_tag": config.split_tag,
        "cv_tag": config.cv_tag,
        "generated_at": now_str(),
        "protocol": {
            "folds": int(protocol["folds"]),
            "repeats": int(protocol["repeats"]),
            "seed": int(protocol["seed"]),
            "bin_edges": list(protocol["bin_edges"]),
        },
        "winner": ranked[0][0],
        "winner_name": MODEL_NAMES[ranked[0][0]],
        "se": float(se),
        "band": float(band),
        "tie_break": bool(tie_break),
        "ranking": [
            {
                "model": model,
                "name": MODEL_NAMES[model],
                "mae_mean": summary["aggregate"]["mae_mean"],
                "mae_sd": summary["aggregate"]["mae_sd"],
                "rmse_mean": summary["aggregate"]["rmse_mean"],
                "r2_mean": summary["aggregate"]["r2_mean"],
                "wins": int(wins.get(model, 0)),
                "test": summary.get("test"),
            }
            for model, summary in ranked
        ],
        "test_note": "Test tidak dipakai untuk memilih model; test hanya evaluasi akhir.",
    }
    write_json(repeated_cv_summary_path(config), payload)
    return ranked, se, band, tie_break


def load_compare_results(config):
    """Rekonstruksi hasil compare untuk jalur 'sudah lengkap' di notebook."""
    payload = read_json(repeated_cv_summary_path(config))
    protocol = payload.get("protocol", {})
    ranked = []
    for entry in payload["ranking"]:
        summary = {
            "name": entry["name"],
            "aggregate": {
                "mae_mean": entry["mae_mean"],
                "mae_sd": entry["mae_sd"],
                "rmse_mean": entry["rmse_mean"],
                "r2_mean": entry["r2_mean"],
                "wins": entry.get("wins", 0),
            },
            "test": entry.get("test"),
            "protocol": protocol,
        }
        ranked.append((entry["model"], summary))
    return (
        ranked,
        float(payload["se"]),
        float(payload["band"]),
        bool(payload["tie_break"]),
    )


def shap_stage(config):
    top_path = repeated_cv_summary_path(config)
    if top_path.exists():
        model_key = read_json(top_path)["winner"]
    else:
        ranked, _, _, _ = compare_stage(config)
        model_key = ranked[0][0]

    # Buang artefak pemenang lama bila winner berubah.
    for candidate in MODEL_ORDER:
        if candidate == model_key:
            continue
        for path in shap_artifact_paths(config, candidate).values():
            if path.exists():
                path.unlink()

    _, test_df, split_features, _ = load_split(config)
    features = _select_model_features(config, split_features, test_df)
    test_features = test_df[features].to_numpy(dtype="float32")
    test_pci = test_df[PCI].to_numpy(dtype="float32")
    test_road_info = test_df[[ROAD_ID, *METADATA]].reset_index(drop=True)

    result = explain_model(
        model_key,
        config,
        test_features=test_features,
        feature_names=features,
    )
    type_ranking = distress_type_table(result["values"], test_features, features)
    engineered = engineered_table(result["values"], features)
    values_table = build_shap_values_table(
        result,
        road_info=test_road_info,
        actual=test_pci,
    )
    paths = save_shap_outputs(
        result,
        type_ranking,
        values_table,
        config=config,
        engineered=engineered,
    )
    return {
        "result": result,
        "type_ranking": type_ranking,
        "engineered": engineered,
        "values_table": values_table,
        "paths": paths,
    }


def load_shap_results(config, model_key=None):
    """Rekonstruksi hasil SHAP untuk jalur 'sudah lengkap' di notebook."""
    if model_key is None:
        model_key = read_json(repeated_cv_summary_path(config))["winner"]
    paths = shap_artifact_paths(config, model_key)
    shap_meta = read_json(paths["meta"])
    features = shap_meta.get("feature_names") or config.model_features
    type_ranking = pd.read_csv(paths["type_ranking"])
    engineered = pd.read_csv(paths["engineered_ranking"])
    values_table = pd.read_csv(paths["values"])
    shap_cols = [f"shap_{name}" for name in features]
    if all(column in values_table.columns for column in shap_cols):
        values = values_table[shap_cols].to_numpy(dtype=float)
    else:
        values = np.zeros((len(values_table), len(features)))
    result = {
        "model": shap_meta["model"],
        "model_key": model_key,
        "explainer": shap_meta["explainer"],
        "baseline_pci": shap_meta["baseline_pci"],
        "base_value": shap_meta["base_value"],
        "feature_names": features,
        "values": values,
        "predicted": values_table["predicted"].to_numpy(dtype=float),
    }
    return {
        "result": result,
        "type_ranking": type_ranking,
        "engineered": engineered,
        "values_table": values_table,
        "paths": paths,
    }


def stage_artifacts(config):
    """Satu-satunya daftar artefak per stage; kunci = path relatif ROOT_DIR."""
    artifacts = {stage: {} for stage in STAGE_ORDER}

    sdir = split_dir(config)
    for name in ("train.csv", "test.csv", "meta.json"):
        artifacts["split"][rel(sdir / name)] = sdir / name
    dist = distribution_figure_path(config)
    artifacts["split"][rel(dist)] = dist

    for model in config.models:
        model_artifacts = artifacts[model]
        paths = [
            repeated_cv_folds_path(config),
            tuned_params_path(model, config),
            repeated_cv_repeats_path(model, config),
            repeated_cv_model_summary_path(model, config),
            model_path(model, config),
            test_predictions_path(model, config),
            model_figure_path(FIGURE_NAMES[model]["mae"], model, config),
            model_figure_path(FIGURE_NAMES[model]["oof"], model, config),
        ]
        paths += [
            repeated_cv_oof_path(model, repeat, config)
            for repeat in range(1, config.repeats + 1)
        ]
        for path in paths:
            model_artifacts[rel(path)] = path

    summary = repeated_cv_summary_path(config)
    artifacts["compare"][rel(summary)] = summary

    # Nama figur SHAP bergantung pada pemenang compare; sebelum ada, pakai placeholder.
    winner = "<model>"
    if summary.exists():
        winner = read_json(summary).get("winner") or winner
    for path in shap_artifact_paths(config, winner).values():
        artifacts["shap"][rel(path)] = path

    return artifacts


def is_stage_complete(stage, config):
    if stage not in STAGE_ORDER:
        raise ValueError(f"Stage tidak dikenal: {stage}")
    paths = stage_artifacts(config)[stage]
    return all(path.exists() for path in paths.values())


def check_artifacts(config):
    if pipeline_lock_path(config).exists():
        return ArtifactStatus("busy", ())

    pending = tuple(s for s in STAGE_ORDER if not is_stage_complete(s, config))
    if len(pending) == len(STAGE_ORDER):
        return ArtifactStatus("absent", pending)
    return ArtifactStatus("complete" if not pending else "partial", pending)


def acquire_lock(config):
    path = pipeline_lock_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise PipelineBusyError(
            f"Pipeline sedang berjalan (lock ada): {rel(path)}. "
            "Hapus file lock jika run sebelumnya terhenti."
        ) from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(f"pid={os.getpid()} | {now_str()}\n")
    return path


def release_lock(config):
    path = pipeline_lock_path(config)
    if path.exists():
        path.unlink()


def _execute_stage(stage, config, show_summary=True):
    """Dispatcher satu arah: dipakai CLI maupun notebook (lewat ensure_stage)."""
    if stage == "split":
        return ensure_split(config)
    if stage in MODEL_ORDER:
        return run_model_stage(stage, config, show_summary=show_summary)
    if stage == "compare":
        return compare_stage(config)
    if stage == "shap":
        return shap_stage(config)
    raise ValueError(f"Stage tidak dikenal: {stage}")


def _load_stage(stage, config):
    if stage == "split":
        return load_split_results(config)
    if stage in MODEL_ORDER:
        return load_repeated_cv_model_summary(stage, config)
    if stage == "compare":
        return load_compare_results(config)
    if stage == "shap":
        winner = read_json(repeated_cv_summary_path(config))["winner"]
        return load_shap_results(config, winner)
    raise ValueError(f"Stage tidak dikenal: {stage}")


def _invalidate_downstream(stage, config):
    """Buang artefak hilir yang menjadi basi saat sebuah stage dijalankan ulang."""
    if stage == "split":
        # Split dipakai bersama; bersihkan seluruh hasil CV untuk semua feature_set.
        shutil.rmtree(cv_tag_dir(config), ignore_errors=True)
    elif stage in MODEL_ORDER:
        summary = repeated_cv_summary_path(config)
        if summary.exists():
            summary.unlink()
        shutil.rmtree(shap_output_dir(config), ignore_errors=True)


@contextmanager
def stage_run(stage, config):
    """Context manager untuk eksekusi stage: cek lock, invalidasi hilir, tulis config."""
    if stage not in STAGE_ORDER:
        raise ValueError(f"Stage tidak dikenal: {stage}")
    if pipeline_lock_path(config).exists():
        raise PipelineBusyError(
            f"Pipeline sedang berjalan (lock ada): {rel(pipeline_lock_path(config))}."
        )
    _invalidate_downstream(stage, config)
    acquire_lock(config)
    try:
        write_config_metadata(config)
        yield
    finally:
        release_lock(config)


def ensure_stage(stage, config, show_summary=False):
    """Pintu tunggal notebook/CLI: load bila lengkap, jika tidak jalankan."""
    if stage not in STAGE_ORDER:
        raise ValueError(f"Stage tidak dikenal: {stage}")

    if is_stage_complete(stage, config):
        return _load_stage(stage, config)

    with stage_run(stage, config):
        return _execute_stage(stage, config, show_summary=show_summary)


def run_pipeline(config):
    """Eksekusi CLI `--force`: hapus artefak config ini lalu jalankan semua stage."""
    _FOLDS_CACHE.clear()
    shutil.rmtree(cv_root_dir(config), ignore_errors=True)
    acquire_lock(config)
    try:
        write_config_metadata(config)
        for stage in STAGE_ORDER:
            _execute_stage(stage, config)
    finally:
        release_lock(config)


def parse_args(argv=None):
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Repeated stratified group CV untuk dataset PCI. "
        "Tanpa argumen memakai config default."
    )
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--n-seed", type=int, default=defaults.n_seed)
    parser.add_argument("--test-size", type=float, default=defaults.test_size)
    parser.add_argument("--share-tol", type=float, default=defaults.share_tol)
    parser.add_argument("--pci-min", type=int, default=defaults.pci_min)
    parser.add_argument("--folds", type=int, default=defaults.folds)
    parser.add_argument("--repeats", type=int, default=defaults.repeats)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--threads", type=int, default=defaults.threads)
    parser.add_argument("--tune-iter", type=int, default=defaults.tune_iter)
    parser.add_argument(
        "--feature-set",
        choices=list(FEATURE_SET_CHOICES),
        default=defaults.feature_set,
        help="Skenario fitur: baseline (55 raw) atau engineered (55 raw + 5 fitur ASTM).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Timpa artefak config ini meski sudah lengkap",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = PipelineConfig(
        dataset=args.dataset,
        n_seed=args.n_seed,
        test_size=args.test_size,
        share_tol=args.share_tol,
        pci_min=args.pci_min,
        folds=args.folds,
        repeats=args.repeats,
        seed=args.seed,
        tune_iter=args.tune_iter,
        threads=args.threads,
        feature_set=args.feature_set,
    )

    out_rel = rel(cv_root_dir(config))
    mode = "force overwrite" if args.force else "check artifacts"
    print(f"Run  : {config.tag} ({mode})")
    print(
        f"Cfg  : feature_set={config.feature_set} ({len(config.model_features)} fitur) | "
        f"models={','.join(config.models)} | "
        f"cv={config.folds}x{config.repeats} (stratified-group) | "
        f"tune={config.tune_iter} | threads={config.threads}"
    )
    print(f"Out  : {out_rel}\n")

    status = check_artifacts(config)
    if status.status == "busy":
        print("Pipeline sedang berjalan (lock ada).")
        return 1

    start = time.perf_counter()
    if args.force:
        print("Mode force: menimpa seluruh artefak config ini.")
        run_pipeline(config)
    elif status.status == "complete":
        print(f"Artefak sudah ada: {out_rel}. Tidak ada stage dijalankan.")
        print("Gunakan --force untuk menimpa.")
        return 0
    else:
        print(f"Artefak {status.status}: jalankan {', '.join(status.pending)}.")
        for stage in STAGE_ORDER:
            ensure_stage(stage, config, show_summary=True)
    elapsed = time.perf_counter() - start
    print(f"\nSelesai dalam {elapsed:.1f}s | Artifacts: split/, rf/, xgb/, ann/, shap/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
