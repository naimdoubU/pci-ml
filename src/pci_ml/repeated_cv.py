"""Pipeline repeated stratified group CV untuk dataset PCI.

Contoh:
    python -m pci_ml.repeated_cv --stage split
    python -m pci_ml.repeated_cv --smoke --models rf --repeats 1
    python -m pci_ml.repeated_cv --models rf,xgb,ann --repeats 10 --folds 5 --threads 1 --resume
    python -m pci_ml.repeated_cv --stage final --resume
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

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
    stable_hash,
)
from pci_ml.data import (
    METADATA,
    PCI,
    ROAD_ID,
    DataSplit,
    ModelInput,
    clean_data,
    engineer_features,
    load_data,
    to_density,
)
from pci_ml.evaluation import (
    cv_predictions_path,
    eval_path,
    load_eval,
    model_dir,
    model_path,
    read_json,
    repeated_cv_config_path,
    repeated_cv_fold_predictions_path,
    repeated_cv_fold_result_path,
    repeated_cv_folds_path,
    repeated_cv_model_dir,
    repeated_cv_model_folds_path,
    repeated_cv_model_summary_path,
    repeated_cv_oof_path,
    repeated_cv_repeats_path,
    repeated_cv_root,
    repeated_cv_state_path,
    repeated_cv_summary_path,
    save_test_predictions,
    write_json_atomic,
)
from pci_ml.model import score_prediction
from pci_ml.paths import ROOT_DIR, figure_path, test_predictions_path
from pci_ml.plots import plot_repeated_cv
from pci_ml.random_forest import best_rf_candidate, save_rf
from pci_ml.xgboost import best_xgb_candidate, save_xgb

MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "ann": "ANN"}
MODEL_ORDER = ("rf", "xgb", "ann")
FIGURE_NAMES = {
    "rf": "03_performa_repeated_cv_rf.png",
    "xgb": "04_performa_repeated_cv_xgb.png",
    "ann": "05_performa_repeated_cv_ann.png",
}

DEFAULT_SPLIT_PARAMS = {
    "n_seed": 100,
    "test_size": 0.2,
    "share_tol": 0.01,
    "pci_min": 0,
}

# Ruang pencarian cadangan agar pipeline bisa berjalan dari nol artefak
# (tanpa *_eval.json) memakai --mode tune-stratified.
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

log = logging.getLogger("pci_ml.repeated_cv")


def now_str():
    return datetime.now().strftime("%Y-%m-%d | %H:%M:%S")


def setup_logging(tag, level="INFO"):
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"repeated_cv_{tag}_{datetime.now():%Y%m%d_%H%M%S}.log"

    handlers = [
        logging.FileHandler(path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="[%(asctime)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    log.info("Log pipeline: %s", path.relative_to(ROOT_DIR).as_posix())
    return path


@dataclass
class Budget:
    hours: float | None = None
    start: float = field(default_factory=time.monotonic)

    def elapsed(self):
        return time.monotonic() - self.start

    def exhausted(self):
        return self.hours is not None and self.elapsed() >= self.hours * 3600

    def remaining(self):
        if self.hours is None:
            return None
        return max(0.0, self.hours * 3600 - self.elapsed())

    def as_text(self):
        if self.hours is None:
            return "tanpa batas"
        return f"{self.hours:.2f} jam"


def split_params_from_args(args):
    return {
        "n_seed": int(args.n_seed),
        "test_size": float(args.test_size),
        "share_tol": float(args.share_tol),
        "pci_min": int(args.pci_min),
    }


def split_tag(params):
    return DataSplit.make_tag(params)


def split_dir(args, params):
    return ROOT_DIR / "datasets" / Path(args.dataset).stem / split_tag(params)


def ensure_split(args, params):
    out_dir = split_dir(args, params)
    required = ("train.csv", "test.csv", "meta.json")
    if all((out_dir / name).exists() for name in required):
        log.info("Split sudah tersedia: %s", out_dir.relative_to(ROOT_DIR).as_posix())
        return split_tag(params)

    log.info("Split belum ada; membuat split 80/20 dari dataset mentah")
    raw = load_data(args.dataset)
    df, features = clean_data(raw)
    df, features = to_density(df, features)
    df, features = engineer_features(df, features)
    result = DataSplit(df, features, args.dataset, params).run()
    log.info("Split selesai: %s", result["summary"].replace("\n", " | "))
    return split_tag(params)


def load_split(args, params):
    mi = ModelInput(args.dataset)
    tag = mi.find(params)
    if tag is None:
        raise FileNotFoundError(
            "Split belum tersedia. Jalankan: "
            ".venv\\Scripts\\python.exe -m pci_ml.repeated_cv --stage split"
        )
    train_df, test_df, features, meta = mi.load(tag)
    return train_df, test_df, features, meta


def resolve_model_info(args, params, train_features, train_pci, train_roads, repeats, out_dir):
    """Muat hyperparameter dari eval JSON, atau tuning sekali jika diminta."""
    info = {}

    for model in args.models:
        path = eval_path(model, args.dataset, params)
        eval_data = None
        if path.exists():
            eval_data = load_eval(
                model, args.dataset, params, warn_stale=False)

        if eval_data is None and args.mode == "reuse":
            raise FileNotFoundError(
                f"Input evaluasi tidak ditemukan: {path.relative_to(ROOT_DIR).as_posix()}. "
                "Untuk memulai dari nol artefak, jalankan dengan "
                "--mode tune-stratified (tuning sekali) atau sediakan *_eval.json."
            )

        search_space = (
            eval_data.get("search_space", {}) if eval_data is not None else {}
        ) or DEFAULT_SEARCH_SPACES[model]

        if args.mode == "reuse":
            best_params = eval_data["best_params"]
            best_mae = eval_data.get("best_mae")
        else:
            tuned_path = repeated_cv_model_dir(model, args.dataset, params, args.smoke) / "tuned_params.json"
            if tuned_path.exists() and not args.fresh:
                tuned = read_json(tuned_path)
                log.info("%s: memakai hasil tuning tersimpan", model)
            else:
                log.info("%s: tuning stratified group (%d kandidat)", model, args.tune_iter)
                tuned = tune_model(
                    model, search_space, train_features, train_pci, train_roads,
                    repeats, args,
                )
                write_json_atomic(tuned_path, tuned)
            best_params = tuned["best_params"]
            best_mae = tuned.get("best_mae")

        info[model] = {
            "best_params": best_params,
            "search_space": search_space,
            "best_mae": best_mae,
            "params_hash": stable_hash(best_params),
        }

    return info


def tune_model(model, search_space, features, target, groups, repeats, args):
    tuning_folds = [
        (fold["train_idx"], fold["valid_idx"])
        for fold in repeats[0]["folds"]
    ]
    candidates = list(ParameterSampler(
        search_space,
        n_iter=min(args.tune_iter, max(1, args.tune_iter)),
        random_state=args.seed,
    ))

    if model == "rf":
        best_mae, best_params, _ = best_rf_candidate(
            candidates, features, target, args.seed, tuning_folds)
    elif model == "xgb":
        best_mae, best_params, _ = best_xgb_candidate(
            candidates, features, target, args.seed, tuning_folds)
    elif model == "ann":
        best_mae, best_params, _ = best_ann_candidate(
            candidates, features, target, args.seed, tuning_folds,
            epochs=ANN_EPOCHS, patience=ANN_PATIENCE, groups=groups)
    else:
        raise ValueError(f"Model tidak dikenal: {model}")

    return {
        "model": model,
        "best_params": best_params,
        "best_mae": float(best_mae),
        "n_iter": len(candidates),
        "tuning_folds": "repeat_1",
        "tuned_at": now_str(),
    }


def build_config(args, params, features, train_df, test_df, info):
    payload = {
        "format_version": 1,
        "dataset": args.dataset,
        "split_params": params,
        "split_tag": split_tag(params),
        "models": list(args.models),
        "folds": int(args.folds),
        "repeats": int(args.repeats),
        "seed": int(args.seed),
        "bin_edges": list(args.bin_edges),
        "mode": args.mode,
        "splitter": {
            "name": "repeated_stratified_group",
            "version": 1,
            "size_weight": 10.0,
            "max_iter": 20000,
        },
        "features": list(features),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "model_params_hash": {
            model: value["params_hash"] for model, value in info.items()
        },
    }
    payload["config_hash"] = stable_hash(payload)
    payload["created_at"] = now_str()
    return payload


def prepare_out_dir(args, params):
    out_dir = repeated_cv_root(args.dataset, params, args.smoke)
    if args.fresh and out_dir.exists():
        log.info("--fresh: menghapus %s", out_dir.relative_to(ROOT_DIR).as_posix())
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def check_or_write_config(args, params, out_dir, config):
    path = repeated_cv_config_path(args.dataset, params, args.smoke)
    if path.exists():
        existing = read_json(path)
        if existing.get("config_hash") != config["config_hash"]:
            raise RuntimeError(
                "Config repeated CV berubah (config_hash berbeda). "
                "Gunakan --fresh jika memang ingin memulai ulang, "
                "atau kembalikan parameter/models/repeats seperti sebelumnya."
            )
        log.info("Config cocok: %s", config["config_hash"])
    else:
        write_json_atomic(path, config)
        log.info("Config ditulis: %s", path.relative_to(ROOT_DIR).as_posix())


def fold_key(model, repeat, fold):
    return f"{model}/repeat_{repeat:02d}/fold_{fold:02d}"


def total_folds(args):
    return len(args.models) * args.repeats * args.folds


def scan_completed(args, params, config_hash):
    completed = set()
    for model in args.models:
        for repeat in range(1, args.repeats + 1):
            for fold in range(1, args.folds + 1):
                path = repeated_cv_fold_result_path(
                    model, repeat, fold, args.dataset, params, args.smoke)
                if not path.exists():
                    continue
                try:
                    payload = read_json(path)
                except Exception:
                    continue
                if payload.get("config_hash") == config_hash:
                    completed.add(fold_key(model, repeat, fold))
    return completed


def next_incomplete(args, completed):
    for model in args.models:
        for repeat in range(1, args.repeats + 1):
            for fold in range(1, args.folds + 1):
                key = fold_key(model, repeat, fold)
                if key not in completed:
                    return key
    return None


def write_state(args, params, config_hash, **kwargs):
    path = repeated_cv_state_path(args.dataset, params, args.smoke)
    existing = read_json(path) if path.exists() else {}
    existing.update(kwargs)
    existing["config_hash"] = config_hash
    existing["updated_at"] = now_str()
    write_json_atomic(path, existing)
    return existing


def eta_text(elapsed, done, total):
    if done <= 0:
        return "?"
    remaining = elapsed / done * max(0, total - done)
    return str(timedelta(seconds=int(remaining)))


def mark_state_unless_complete(args, params, status, stop_reason):
    """Tandai state hanya jika run sebelumnya belum selesai.

    Error argumen (misalnya config hash berbeda) tidak boleh mengubah status
    run yang sudah complete menjadi failed.
    """
    state_path = repeated_cv_state_path(args.dataset, params, args.smoke)
    config_path = repeated_cv_config_path(args.dataset, params, args.smoke)
    if not state_path.exists() or not config_path.exists():
        return

    existing = read_json(state_path)
    if existing.get("status") == "complete":
        log.warning("State sebelumnya sudah complete; status tidak diubah.")
        return

    write_state(
        args, params, read_json(config_path)["config_hash"],
        status=status, stop_reason=stop_reason,
    )


def _fit_predict(model, params, x_train, y_train, x_valid, groups, model_seed, threads):
    start = time.perf_counter()
    fit_params = dict(params)

    if model == "rf":
        fit_params.pop("n_jobs", None)
        estimator = RandomForestRegressor(
            **fit_params, random_state=model_seed, n_jobs=threads)
        estimator.fit(x_train, y_train)
        predicted = estimator.predict(x_valid)
    elif model == "xgb":
        fit_params.pop("n_jobs", None)
        estimator = XGBRegressor(
            **fit_params, random_state=model_seed, n_jobs=threads, verbosity=0)
        estimator.fit(x_train, y_train)
        predicted = estimator.predict(x_valid)
    elif model == "ann":
        estimator = train_ann(
            fit_params, x_train, y_train, model_seed,
            epochs=ANN_EPOCHS, patience=ANN_PATIENCE, groups=groups)
        predicted = predict_ann(estimator, x_valid)
    else:
        raise ValueError(f"Model tidak dikenal: {model}")

    return estimator, np.asarray(predicted, dtype=float), time.perf_counter() - start


def save_fold_artifacts(args, params, config_hash, model, repeat, fold, fold_data,
                        train_roads, y_valid, predicted, fit_seconds, model_seed):
    result_path = repeated_cv_fold_result_path(
        model, repeat, fold, args.dataset, params, args.smoke)
    prediction_path = repeated_cv_fold_predictions_path(
        model, repeat, fold, args.dataset, params, args.smoke)

    valid_idx = np.asarray(fold_data["valid_idx"])
    table = pd.DataFrame({
        "row_index": valid_idx,
        "road_id": train_roads[valid_idx],
        "actual": np.asarray(y_valid, dtype=float),
        "predicted": np.asarray(predicted, dtype=float),
        "residual": np.asarray(y_valid, dtype=float) - np.asarray(predicted, dtype=float),
        "repeat": repeat,
        "fold": fold,
    })
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(prediction_path, index=False)

    metrics = score_prediction(y_valid, predicted)
    payload = {
        "model": model,
        "repeat": int(repeat),
        "fold": int(fold),
        "config_hash": config_hash,
        "model_seed": int(model_seed),
        "n_train": int(len(fold_data["train_idx"])),
        "n_valid": int(len(valid_idx)),
        "train_roads": sorted(set(train_roads[np.asarray(fold_data["train_idx"])].tolist())),
        "valid_roads": list(fold_data["valid_roads"]),
        "metrics": {key: float(value) for key, value in metrics.items()},
        "fit_seconds": float(fit_seconds),
        "saved_at": now_str(),
    }
    write_json_atomic(result_path, payload)
    return payload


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


def assemble_model(args, params, config_hash, model, info, train_pci, train_roads, out_dir):
    model_out = repeated_cv_model_dir(model, args.dataset, params, args.smoke)
    model_out.mkdir(parents=True, exist_ok=True)

    repeat_rows = []
    oof_vectors = []
    fold_vectors = []
    bin_rows = []
    road_rows = []

    for repeat in range(1, args.repeats + 1):
        fold_frames = []
        complete = True
        for fold in range(1, args.folds + 1):
            path = repeated_cv_fold_predictions_path(
                model, repeat, fold, args.dataset, params, args.smoke)
            result_path = repeated_cv_fold_result_path(
                model, repeat, fold, args.dataset, params, args.smoke)
            if not path.exists() or not result_path.exists():
                complete = False
                break
            fold_frames.append(pd.read_csv(path))

        if not complete:
            continue

        oof = pd.concat(fold_frames, ignore_index=True)
        oof = oof.sort_values("row_index").reset_index(drop=True)
        if len(oof) != len(train_pci):
            raise RuntimeError(
                f"OOF {model} repeat {repeat} berjumlah {len(oof)}, "
                f"seharusnya {len(train_pci)}"
            )

        predicted = oof["predicted"].to_numpy(dtype=float)
        metrics = score_prediction(train_pci, predicted)
        repeat_rows.append({
            "repeat": int(repeat),
            **{key: float(value) for key, value in metrics.items()},
        })
        oof_vectors.append(predicted)
        fold_vectors.append(oof["fold"].to_numpy(dtype=int))

        oof_path = repeated_cv_oof_path(model, repeat, args.dataset, params, args.smoke)
        oof.to_csv(oof_path, index=False)

        for label, values in per_bin_metrics(train_pci, predicted).items():
            bin_rows.append({"repeat": repeat, "bin": label, **values})
        for road, values in per_road_metrics(train_pci, predicted, train_roads).items():
            road_rows.append({"repeat": repeat, "road": road, **values})

    repeats_df = pd.DataFrame(repeat_rows)
    if not repeats_df.empty:
        repeats_df.to_csv(
            repeated_cv_repeats_path(model, args.dataset, params, args.smoke),
            index=False,
        )
        aggregate = aggregate_repeat_metrics(repeats_df)
    else:
        aggregate = {}

    status = "complete" if len(repeats_df) == args.repeats else "partial"
    existing_path = repeated_cv_model_summary_path(
        model, args.dataset, params, args.smoke)
    existing = read_json(existing_path) if existing_path.exists() else {}

    summary = {
        "format_version": 1,
        "model": model,
        "name": MODEL_NAMES[model],
        "status": status,
        "protocol": {
            "folds": int(args.folds),
            "repeats": int(args.repeats),
            "seed": int(args.seed),
            "bin_edges": list(args.bin_edges),
            "splitter": "repeated_stratified_group",
        },
        "params": info["best_params"],
        "search_space": info["search_space"],
        "tuning_best_mae": info.get("best_mae"),
        "aggregate": aggregate,
        "wins": int(aggregate.get("wins", 0)) if aggregate else 0,
        "repeats": repeat_rows,
        "per_bin": summarize_group_rows(bin_rows, "bin"),
        "per_road": summarize_group_rows(road_rows, "road"),
        "test": existing.get("test"),
        "artifacts": {
            "folds": repeated_cv_model_folds_path(
                model, args.dataset, params, args.smoke).relative_to(ROOT_DIR).as_posix(),
            "repeats": repeated_cv_repeats_path(
                model, args.dataset, params, args.smoke).relative_to(ROOT_DIR).as_posix(),
            "summary": existing_path.relative_to(ROOT_DIR).as_posix(),
        },
        "updated_at": now_str(),
    }

    if status == "complete":
        figure_name = FIGURE_NAMES[model]
        if args.smoke:
            figure_name = f"smoke_{figure_name}"
        figure = figure_path(figure_name, args.dataset, params)
        plot_repeated_cv(
            train_pci,
            oof_vectors,
            fold_vectors,
            repeats_df,
            model_name=MODEL_NAMES[model],
            save_path=figure,
        )
        summary["artifacts"]["figure"] = figure.relative_to(ROOT_DIR).as_posix()

    write_json_atomic(existing_path, summary)
    log.info(
        "%s: %d/%d repeat selesai | status %s",
        model, len(repeats_df), args.repeats, status,
    )
    if aggregate:
        log.info(
            "%s: mean MAE %.3f ± %.3f | RMSE %.3f | R2 %.3f",
            model, aggregate["mae_mean"], aggregate["mae_sd"],
            aggregate["rmse_mean"], aggregate["r2_mean"],
        )
    return summary


def write_top_summary(args, params, config_hash, out_dir):
    summaries = {}
    for model in args.models:
        path = repeated_cv_model_summary_path(model, args.dataset, params, args.smoke)
        if path.exists():
            summaries[model] = read_json(path)

    complete = all(
        summaries.get(model, {}).get("status") == "complete"
        for model in args.models
    )

    payload = {
        "format_version": 1,
        "dataset": args.dataset,
        "split_tag": split_tag(params),
        "config_hash": config_hash,
        "generated_at": now_str(),
        "status": "complete" if complete else "partial",
        "protocol": {
            "folds": int(args.folds),
            "repeats": int(args.repeats),
            "seed": int(args.seed),
            "bin_edges": list(args.bin_edges),
        },
    }

    if complete:
        compute_wins(summaries, MODEL_ORDER)
        for model, summary in summaries.items():
            pipeline_summary = repeated_cv_model_summary_path(
                model, args.dataset, params, args.smoke)
            write_json_atomic(pipeline_summary, summary)

        ranked, se, band, tie_break = rank_models_repeated(summaries, MODEL_ORDER)
        payload.update({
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
                    "wins": int(summary["aggregate"].get("wins", 0)),
                    "test": summary.get("test"),
                }
                for model, summary in ranked
            ],
            "test_note": "Test tidak dipakai untuk memilih model; test hanya evaluasi akhir.",
        })
    else:
        payload["models"] = {
            model: {
                "status": summary.get("status"),
                "completed_repeats": len(summary.get("repeats", [])),
                "aggregate": summary.get("aggregate"),
            }
            for model, summary in summaries.items()
        }

    write_json_atomic(
        repeated_cv_summary_path(args.dataset, params, args.smoke), payload)
    return payload


def run_cv(args, params, budget):
    train, test, features, meta = load_split(args, params)
    train_df, test_df = train, test
    train_pci = train_df[PCI].to_numpy(dtype=float)
    train_roads = train_df[ROAD_ID].to_numpy()
    train_features = train_df[features].to_numpy(dtype=float)

    out_dir = prepare_out_dir(args, params)

    log.info("Membuat fold repeated stratified group: %d fold x %d repeat",
             args.folds, args.repeats)
    repeats = make_repeated_stratified_group_folds(
        train_df, train_pci, train_roads,
        n_splits=args.folds, n_repeats=args.repeats,
        seed=args.seed, bin_edges=args.bin_edges,
    )
    folds_df = folds_to_dataframe(repeats, train_pci, train_roads, args.bin_edges)

    info = resolve_model_info(
        args, params, train_features, train_pci, train_roads, repeats, out_dir)
    config = build_config(args, params, features, train_df, test_df, info)
    check_or_write_config(args, params, out_dir, config)

    # Tulis audit fold setelah config cocok, agar percobaan dengan argumen
    # berbeda tidak menimpa audit run yang sudah ada.
    folds_df.to_csv(repeated_cv_folds_path(args.dataset, params, args.smoke), index=False)

    for repeat in repeats:
        for fold in repeat["folds"]:
            log.info(
                "fold repeat %02d fold %02d | n=%d | roads=%d | bins=%s",
                repeat["repeat"], fold["fold"], fold["n_valid"],
                len(fold["valid_roads"]), fold["bin_counts"],
            )

    completed = (
        scan_completed(args, params, config["config_hash"])
        if args.resume else set()
    )
    total = total_folds(args)
    started_at = now_str()
    state = write_state(
        args, params, config["config_hash"],
        status="running", mode="cv", started_at=started_at,
        time_budget_hours=args.time_budget_hours,
        completed_folds=len(completed), total_folds=total,
        completed_by_model=_completed_by_model(args, completed),
        stop_reason=None,
    )

    for model in args.models:
        model_out = repeated_cv_model_dir(model, args.dataset, params, args.smoke)
        model_out.mkdir(parents=True, exist_ok=True)
        repeated_cv_model_folds_path(model, args.dataset, params, args.smoke).write_text(
            folds_df.to_csv(index=False), encoding="utf-8")

        for repeat in range(1, args.repeats + 1):
            for fold in range(1, args.folds + 1):
                key = fold_key(model, repeat, fold)
                if key in completed:
                    continue

                if budget.exhausted():
                    state = write_state(
                        args, params, config["config_hash"],
                        status="paused", mode="cv", stop_reason="time_budget",
                        completed_folds=len(completed), total_folds=total,
                        completed_by_model=_completed_by_model(args, completed),
                        last_fold=state.get("last_fold"),
                        next_fold=key,
                        elapsed_seconds=round(budget.elapsed(), 1),
                    )
                    log.warning(
                        "Time budget habis. Berhenti dengan rapi sebelum %s. "
                        "Lanjutkan dengan --resume.", key)
                    write_top_summary(args, params, config["config_hash"], out_dir)
                    return False

                fold_data = repeats[repeat - 1]["folds"][fold - 1]
                train_idx = np.asarray(fold_data["train_idx"])
                valid_idx = np.asarray(fold_data["valid_idx"])
                model_seed = args.seed + (repeat - 1) * 100 + (fold - 1)

                log.info(
                    "%s repeat %02d/%02d fold %02d/%02d | n=%d | mulai",
                    model, repeat, args.repeats, fold, args.folds,
                    len(valid_idx),
                )
                estimator, predicted, fit_seconds = _fit_predict(
                    model,
                    info[model]["best_params"],
                    train_features[train_idx],
                    train_pci[train_idx],
                    train_features[valid_idx],
                    train_roads[train_idx],
                    model_seed,
                    args.threads,
                )
                payload = save_fold_artifacts(
                    args, params, config["config_hash"], model,
                    repeat, fold, fold_data,
                    train_roads, train_pci[valid_idx], predicted,
                    fit_seconds, model_seed,
                )
                del estimator

                completed.add(key)
                done = len(completed)
                state = write_state(
                    args, params, config["config_hash"],
                    status="running", mode="cv",
                    completed_folds=done, total_folds=total,
                    completed_by_model=_completed_by_model(args, completed),
                    last_fold=key, next_fold=next_incomplete(args, completed),
                    elapsed_seconds=round(budget.elapsed(), 1),
                    eta=eta_text(budget.elapsed(), done, total),
                )
                log.info(
                    "%s repeat %02d/%02d fold %02d/%02d | MAE %.3f | %.1fs | "
                    "progress %d/%d | ETA %s",
                    model, repeat, args.repeats, fold, args.folds,
                    payload["metrics"]["mae"], fit_seconds,
                    done, total, eta_text(budget.elapsed(), done, total),
                )

        summary = assemble_model(
            args, params, config["config_hash"], model, info[model],
            train_pci, train_roads, out_dir,
        )

        if summary["status"] != "complete" and budget.exhausted():
            state = write_state(
                args, params, config["config_hash"],
                status="paused", mode="cv", stop_reason="time_budget",
                completed_folds=len(completed), total_folds=total,
                completed_by_model=_completed_by_model(args, completed),
                last_fold=state.get("last_fold"),
                next_fold=next_incomplete(args, completed),
                elapsed_seconds=round(budget.elapsed(), 1),
            )
            log.warning("Time budget habis setelah %s. Lanjutkan dengan --resume.", model)
            write_top_summary(args, params, config["config_hash"], out_dir)
            return False

    top = write_top_summary(args, params, config["config_hash"], out_dir)
    state = write_state(
        args, params, config["config_hash"],
        status="complete" if top["status"] == "complete" else "partial",
        mode="cv", stop_reason=None,
        completed_folds=len(completed), total_folds=total,
        completed_by_model=_completed_by_model(args, completed),
        last_fold=state.get("last_fold"), next_fold=None,
        elapsed_seconds=round(budget.elapsed(), 1),
    )
    return top["status"] == "complete"


def _completed_by_model(args, completed):
    result = {model: 0 for model in args.models}
    for key in completed:
        model = key.split("/")[0]
        if model in result:
            result[model] += 1
    return result


def backup_legacy(args, params):
    legacy = model_dir(args.dataset, params) / "legacy_single_cv"
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / "predictions").mkdir(exist_ok=True)

    old_figures = {
        "rf": "03_performa_oof_rf.png",
        "xgb": "04_performa_oof_xgb.png",
        "ann": "05_performa_oof_ann.png",
    }
    figure_legacy = figure_path("01_distribusi_jenis_kerusakan.png", args.dataset, params).parent / "legacy_single_cv"
    figure_legacy.mkdir(parents=True, exist_ok=True)

    backed_up = []
    for model in args.models:
        for src, dst in [
            (model_path(model, args.dataset, params), legacy / model_path(model, args.dataset, params).name),
            (cv_predictions_path(model, args.dataset, params), legacy / cv_predictions_path(model, args.dataset, params).name),
            (test_predictions_path(model, args.dataset, params), legacy / "predictions" / test_predictions_path(model, args.dataset, params).name),
            (figure_path(old_figures[model], args.dataset, params), figure_legacy / old_figures[model]),
        ]:
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
                backed_up.append(src.name)

    readme = legacy / "README.md"
    if not readme.exists():
        readme.write_text(
            "# legacy_single_cv\n\n"
            "Backup artefak sebelum pipeline repeated stratified group CV.\n"
            "Isi folder ini adalah model, prediksi OOF, prediksi test, dan figur\n"
            "dari protokol single GroupKFold lama. Jangan dipakai untuk pemilihan model baru.\n",
            encoding="utf-8",
        )

    if backed_up:
        log.info("Backup legacy: %d file", len(backed_up))


def run_final(args, params, budget):
    train, test, features, meta = load_split(args, params)
    train_df, test_df = train, test
    train_features = train_df[features].to_numpy(dtype=float)
    train_pci = train_df[PCI].to_numpy(dtype=float)
    train_roads = train_df[ROAD_ID].to_numpy()
    test_features = test_df[features].to_numpy(dtype=float)
    test_pci = test_df[PCI].to_numpy(dtype=float)
    test_road_info = test_df[[ROAD_ID, *METADATA]].reset_index(drop=True)

    out_dir = repeated_cv_root(args.dataset, params, args.smoke)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = repeated_cv_config_path(args.dataset, params, args.smoke)
    if not config_path.exists():
        raise FileNotFoundError(
            "Config repeated CV belum ada. Jalankan stage cv terlebih dahulu."
        )
    config = read_json(config_path)
    config_hash = config["config_hash"]

    summaries = {}
    for model in args.models:
        path = repeated_cv_model_summary_path(model, args.dataset, params, args.smoke)
        if not path.exists():
            raise FileNotFoundError(
                f"Summary {model} belum ada. Jalankan stage cv terlebih dahulu."
            )
        summaries[model] = read_json(path)
        if summaries[model].get("status") != "complete":
            raise RuntimeError(
                f"Repeated CV {model} belum selesai "
                f"({summaries[model].get('status')}). Jalankan --stage cv --resume."
            )

    # Jika semua model sudah punya model final + prediksi test + metrik test,
    # jangan sentuh state agar catatan run sebelumnya (elapsed, budget) tetap utuh.
    pending = [
        model for model in args.models
        if not (
            args.resume
            and summaries[model].get("test")
            and model_path(model, args.dataset, params).exists()
            and test_predictions_path(model, args.dataset, params).exists()
        )
    ]
    if not pending:
        log.info("Semua model final sudah lengkap; state tidak diubah.")
        write_top_summary(args, params, config_hash, out_dir)
        return True

    backup_legacy(args, params)
    state = write_state(
        args, params, config_hash,
        status="running", mode="final", stop_reason=None,
        time_budget_hours=args.time_budget_hours,
    )

    for model in args.models:
        summary = summaries[model]
        final_model = model_path(model, args.dataset, params)

        if (args.resume and summary.get("test") and final_model.exists()
                and test_predictions_path(model, args.dataset, params).exists()):
            log.info("%s: final model dan test metrics sudah ada; dilewati", model)
            continue

        if budget.exhausted():
            write_state(
                args, params, config_hash,
                status="paused", mode="final", stop_reason="time_budget",
                next_stage_model=model,
                elapsed_seconds=round(budget.elapsed(), 1),
            )
            log.warning(
                "Time budget habis sebelum final fit %s. Lanjutkan dengan "
                "--stage final --resume.", model)
            return False

        log.info("%s: final fit pada seluruh train", model)
        estimator, _, fit_seconds = _fit_predict(
            model,
            summary["params"],
            train_features,
            train_pci,
            test_features,
            None,
            args.seed,
            args.threads,
        )

        if model == "rf":
            save_rf(estimator, args.dataset, params)
        elif model == "xgb":
            save_xgb(estimator, args.dataset, params)
        else:
            save_ann(estimator, args.dataset, params, features=features)

        predicted = (
            estimator.predict(test_features) if model != "ann"
            else predict_ann(estimator, test_features)
        )
        predicted = np.asarray(predicted, dtype=float)
        save_test_predictions(
            model, args.dataset, params, predicted, test_pci, test_road_info)
        test_score = score_prediction(test_pci, predicted)

        summary["test"] = {key: float(value) for key, value in test_score.items()}
        summary["final_model_path"] = final_model.relative_to(ROOT_DIR).as_posix()
        summary["final_fit_seconds"] = float(fit_seconds)
        summary["updated_at"] = now_str()
        write_json_atomic(
            repeated_cv_model_summary_path(model, args.dataset, params, args.smoke),
            summary,
        )
        log.info(
            "%s: test MAE %.3f | RMSE %.3f | R2 %.3f",
            model, test_score["mae"], test_score["rmse"], test_score["r2"],
        )
        del estimator

    top = write_top_summary(args, params, config_hash, out_dir)
    write_state(
        args, params, config_hash,
        status="complete" if top.get("status") == "complete" else "partial",
        mode="final", stop_reason=None,
        elapsed_seconds=round(budget.elapsed(), 1),
    )
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Repeated stratified group CV untuk dataset PCI.")
    parser.add_argument("--dataset", default="pci-ml-26.xlsx")
    parser.add_argument("--n-seed", type=int, default=DEFAULT_SPLIT_PARAMS["n_seed"])
    parser.add_argument("--test-size", type=float, default=DEFAULT_SPLIT_PARAMS["test_size"])
    parser.add_argument("--share-tol", type=float, default=DEFAULT_SPLIT_PARAMS["share_tol"])
    parser.add_argument("--pci-min", type=int, default=DEFAULT_SPLIT_PARAMS["pci_min"])
    parser.add_argument("--models", default="rf,xgb,ann")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stage", choices=["split", "cv", "final", "all"], default="all")
    parser.add_argument("--mode", choices=["reuse", "tune-stratified"], default="reuse")
    parser.add_argument("--tune-iter", type=int, default=20)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--time-budget-hours", type=float, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.models = [model.strip().lower() for model in args.models.split(",") if model.strip()]
    unknown = [model for model in args.models if model not in MODEL_NAMES]
    if unknown:
        raise SystemExit(f"Model tidak dikenal: {unknown}")

    if args.smoke:
        args.models = args.models[:1] or ["rf"]
        args.repeats = 1
        args.stage = "cv"
        log.info("Smoke mode: model=%s | repeat=%d", args.models[0], args.repeats)

    params = split_params_from_args(args)
    args.bin_edges = list(DEFAULT_BIN_EDGES)
    setup_logging(split_tag(params), args.log_level)

    try:
        torch.set_num_threads(max(1, args.threads))
        try:
            torch.set_num_interop_threads(max(1, args.threads))
        except RuntimeError:
            pass

        budget = Budget(args.time_budget_hours)
        log.info(
            "Mulai | stage=%s | models=%s | folds=%d | repeats=%d | "
            "threads=%d | budget=%s",
            args.stage, ",".join(args.models), args.folds, args.repeats,
            args.threads, budget.as_text(),
        )

        if args.stage == "split":
            ensure_split(args, params)
            log.info("Stage split selesai.")
            return 0

        if args.stage == "final":
            ok = run_final(args, params, budget)
            log.info("Stage final selesai=%s", ok)
            return 0

        ensure_split(args, params)
        ok = run_cv(args, params, budget)
        if args.stage == "all" and ok:
            ok = run_final(args, params, budget)
        log.info("Pipeline selesai=%s", ok)
        return 0

    except KeyboardInterrupt:
        log.warning("Interrupted oleh pengguna. State disimpan.")
        try:
            mark_state_unless_complete(
                args, params, status="paused", stop_reason="interrupted")
        except Exception:
            pass
        return 130
    except Exception:
        log.error("Pipeline gagal:\n%s", traceback.format_exc())
        try:
            mark_state_unless_complete(
                args, params, status="failed", stop_reason="error")
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
