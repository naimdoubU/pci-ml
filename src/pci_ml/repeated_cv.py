"""Pipeline repeated stratified group CV untuk dataset PCI.

Fungsi stage di modul ini dipakai bersama oleh CLI dan notebook:

    python -m pci_ml.repeated_cv --stage split
    python -m pci_ml.repeated_cv --models rf,xgb,ann --repeats 10 --folds 5 --threads 1
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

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
from pci_ml.data import METADATA, PCI, ROAD_ID, DataSplit, prepare_data
from pci_ml.paths import (
    ROOT_DIR,
    figure_path,
    model_path,
    repeated_cv_folds_path,
    repeated_cv_model_dir,
    repeated_cv_model_summary_path,
    repeated_cv_oof_path,
    repeated_cv_repeats_path,
    repeated_cv_summary_path,
    shap_output_dir,
    split_tag,
    test_predictions_path,
)
from pci_ml.plots import plot_repeated_cv
from pci_ml.random_forest import best_rf_candidate, make_rf, save_rf
from pci_ml.shap import (
    build_shap_values_table,
    distress_type_table,
    engineered_table,
    explain_model,
    save_shap_outputs,
)
from pci_ml.xgboost import best_xgb_candidate, make_xgb, save_xgb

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

DEFAULT_SPLIT_PARAMS = {
    "n_seed": 100,
    "test_size": 0.2,
    "share_tol": 0.01,
    "pci_min": 0,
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


def now_str():
    return datetime.now().strftime("%Y-%m-%d | %H:%M:%S")


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def save_test_predictions(model, filename, params, predictions, actual, road_info):
    path = test_predictions_path(model, filename, params)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = road_info.copy()
    table.insert(0, "row_index", range(len(table)))
    table["actual"] = actual
    table["predicted"] = predictions
    table["residual"] = table["actual"] - table["predicted"]
    table.to_csv(path, index=False)
    return path


def load_repeated_cv_summary(filename, params):
    path = repeated_cv_summary_path(filename, params)
    if not path.exists():
        raise FileNotFoundError(
            f"Artefak repeated CV tidak ditemukan: {path.relative_to(ROOT_DIR).as_posix()}. "
            "Jalankan pipeline terlebih dahulu: python -m pci_ml.repeated_cv --stage all"
        )
    return read_json(path)


def load_repeated_cv_model_summary(model, filename, params):
    path = repeated_cv_model_summary_path(model, filename, params)
    if not path.exists():
        raise FileNotFoundError(
            f"Artefak repeated CV tidak ditemukan: {path.relative_to(ROOT_DIR).as_posix()}. "
            "Jalankan pipeline terlebih dahulu: python -m pci_ml.repeated_cv --stage all"
        )
    return read_json(path)


def split_params_from_args(args):
    return {
        "n_seed": int(args.n_seed),
        "test_size": float(args.test_size),
        "share_tol": float(args.share_tol),
        "pci_min": int(args.pci_min),
    }


def load_split(dataset, params):
    out_dir = ROOT_DIR / "datasets" / Path(dataset).stem / split_tag(params)
    for name in ("train.csv", "test.csv", "meta.json"):
        if not (out_dir / name).exists():
            raise FileNotFoundError(
                f"Split tidak ditemukan: {(out_dir / name).relative_to(ROOT_DIR).as_posix()}. "
                "Jalankan tahap split terlebih dahulu: python -m pci_ml.repeated_cv --stage split"
            )
    train_df = pd.read_csv(out_dir / "train.csv")
    test_df = pd.read_csv(out_dir / "test.csv")
    meta = read_json(out_dir / "meta.json")
    return train_df, test_df, meta["features"], meta


def ensure_split(dataset, params):
    out_dir = ROOT_DIR / "datasets" / Path(dataset).stem / split_tag(params)
    required = ("train.csv", "test.csv", "meta.json")
    if all((out_dir / name).exists() for name in required):
        train_df, test_df, features, meta = load_split(dataset, params)
        return {
            "train": train_df,
            "test": test_df,
            "features": features,
            "seed": meta["seed"],
            "gap": meta["gap"],
            "summary": f"Split sudah tersedia: {split_tag(params)} (test holdout tidak diubah)",
        }

    print("Split belum ada; membuat split 80/20 dari dataset mentah")
    df, features = prepare_data(dataset)
    result = DataSplit(df, features, dataset, params).run()
    return result


def tune_model(model, search_space, features, target, groups, repeats, seed, tune_iter):
    tuning_folds = [
        (fold["train_idx"], fold["valid_idx"])
        for fold in repeats[0]["folds"]
    ]
    candidates = list(ParameterSampler(
        search_space,
        n_iter=tune_iter,
        random_state=seed,
    ))

    if model == "rf":
        best_mae, best_params, _ = best_rf_candidate(
            candidates, features, target, seed, tuning_folds)
    elif model == "xgb":
        best_mae, best_params, _ = best_xgb_candidate(
            candidates, features, target, seed, tuning_folds)
    elif model == "ann":
        best_mae, best_params, _ = best_ann_candidate(
            candidates, features, target, seed, tuning_folds,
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


def fit_predict(model, params, x_train, y_train, x_valid, groups, model_seed, n_jobs):
    start = time.perf_counter()
    fit_params = dict(params)
    fit_params.pop("n_jobs", None)

    if model == "rf":
        estimator = make_rf(fit_params, model_seed, n_jobs=n_jobs)
        estimator.fit(x_train, y_train)
        predicted = estimator.predict(x_valid)
    elif model == "xgb":
        estimator = make_xgb(fit_params, model_seed, n_jobs=n_jobs)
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


def run_model_stage(model, dataset, params, folds_n=5, repeats_n=10, seed=42,
                   tune_iter=20, threads=1):
    if model not in MODEL_NAMES:
        raise ValueError(f"Model tidak dikenal: {model}. Pilihan: {sorted(MODEL_NAMES)}")

    # ANN selalu 1 thread agar hasil deterministik dan sama antara CLI dan notebook
    torch.set_num_threads(1)

    summary_path = repeated_cv_model_summary_path(model, dataset, params)
    final_model = model_path(model, dataset, params)
    figure_mae = figure_path(FIGURE_NAMES[model]["mae"], dataset, params)
    figure_oof = figure_path(FIGURE_NAMES[model]["oof"], dataset, params)
    if (
        summary_path.exists()
        and final_model.exists()
        and figure_mae.exists()
        and figure_oof.exists()
    ):
        existing = read_json(summary_path)
        if "test" in existing and existing["test"]:
            return existing

    train_df, test_df, features, meta = load_split(dataset, params)
    train_features = train_df[features].to_numpy(dtype=float)
    train_pci = train_df[PCI].to_numpy(dtype=float)
    train_roads = train_df[ROAD_ID].to_numpy()
    test_features = test_df[features].to_numpy(dtype=float)
    test_pci = test_df[PCI].to_numpy(dtype=float)
    test_road_info = test_df[[ROAD_ID, *METADATA]].reset_index(drop=True)

    model_out = repeated_cv_model_dir(model, dataset, params)
    model_out.mkdir(parents=True, exist_ok=True)

    print(f"Membuat fold repeated stratified group: {folds_n} fold x {repeats_n} repeat")
    repeats = make_repeated_stratified_group_folds(
        train_df, train_pci, train_roads,
        n_splits=folds_n, n_repeats=repeats_n,
        seed=seed, bin_edges=list(DEFAULT_BIN_EDGES),
    )
    folds_df = folds_to_dataframe(repeats, train_pci, train_roads, list(DEFAULT_BIN_EDGES))
    folds_df.to_csv(repeated_cv_folds_path(dataset, params), index=False)

    search_space = DEFAULT_SEARCH_SPACES[model]
    tuned_path = model_out / "tuned_params.json"
    if tuned_path.exists():
        tuned = read_json(tuned_path)
        print(f"{model}: memakai hasil tuning tersimpan")
    else:
        print(f"{model}: tuning stratified group ({tune_iter} kandidat)")
        tuned = tune_model(
            model, search_space, train_features, train_pci, train_roads,
            repeats, seed, tune_iter,
        )
        write_json(tuned_path, tuned)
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

            estimator, predicted, fit_seconds = fit_predict(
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

            fold_frame = pd.DataFrame({
                "row_index": valid_idx,
                "road_id": train_roads[valid_idx],
                "actual": train_pci[valid_idx],
                "predicted": predicted,
                "residual": train_pci[valid_idx] - predicted,
                "repeat": repeat,
                "fold": fold,
            })
            fold_frames.append(fold_frame)

            metrics_fold = score_prediction(train_pci[valid_idx], predicted)
            print(
                f"{model} repeat {repeat:02d}/{repeats_n} fold {fold:02d}/{folds_n} | "
                f"MAE {metrics_fold['mae']:.3f} | {fit_seconds:.1f}s"
            )

        oof = pd.concat(fold_frames, ignore_index=True)
        oof = oof.sort_values("row_index").reset_index(drop=True)
        if len(oof) != len(train_pci):
            raise RuntimeError(
                f"OOF {model} repeat {repeat} berjumlah {len(oof)}, "
                f"seharusnya {len(train_pci)}"
            )

        oof.to_csv(repeated_cv_oof_path(model, repeat, dataset, params), index=False)

        predicted = oof["predicted"].to_numpy(dtype=float)
        metrics = score_prediction(train_pci, predicted)
        repeat_rows.append({
            "repeat": int(repeat),
            **{key: float(value) for key, value in metrics.items()},
        })
        oof_vectors.append(predicted)
        fold_vectors.append(oof["fold"].to_numpy(dtype=int))

        for label, values in per_bin_metrics(train_pci, predicted).items():
            bin_rows.append({"repeat": repeat, "bin": label, **values})
        for road, values in per_road_metrics(train_pci, predicted, train_roads).items():
            road_rows.append({"repeat": repeat, "road": road, **values})

    repeats_df = pd.DataFrame(repeat_rows)
    repeats_df.to_csv(repeated_cv_repeats_path(model, dataset, params), index=False)
    aggregate = aggregate_repeat_metrics(repeats_df)
    aggregate["wins"] = 0

    summary = {
        "model": model,
        "name": MODEL_NAMES[model],
        "wins": 0,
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
            "folds": repeated_cv_folds_path(dataset, params).relative_to(ROOT_DIR).as_posix(),
            "repeats": repeated_cv_repeats_path(model, dataset, params).relative_to(ROOT_DIR).as_posix(),
            "summary": summary_path.relative_to(ROOT_DIR).as_posix(),
            "figure_mae": figure_mae.relative_to(ROOT_DIR).as_posix(),
            "figure_oof": figure_oof.relative_to(ROOT_DIR).as_posix(),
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

    print(f"{model}: final fit pada seluruh train")
    estimator, predicted, fit_seconds = fit_predict(
        model,
        best_params,
        train_features,
        train_pci,
        test_features,
        None,
        seed,
        threads,
    )
    predicted = np.asarray(predicted, dtype=float)

    if model == "rf":
        save_rf(estimator, dataset, params)
    elif model == "xgb":
        save_xgb(estimator, dataset, params)
    else:
        save_ann(estimator, dataset, params, features=features)
    del estimator

    save_test_predictions(model, dataset, params, predicted, test_pci, test_road_info)
    test_score = score_prediction(test_pci, predicted)

    summary["test"] = {key: float(value) for key, value in test_score.items()}
    summary["final_model_path"] = final_model.relative_to(ROOT_DIR).as_posix()
    summary["final_fit_seconds"] = float(fit_seconds)
    write_json(summary_path, summary)

    print(
        f"{model}: mean MAE {aggregate['mae_mean']:.3f} ± {aggregate['mae_sd']:.3f} | "
        f"test MAE {test_score['mae']:.3f} | RMSE {test_score['rmse']:.3f} | R2 {test_score['r2']:.3f}"
    )
    return summary


def compare_stage(dataset, params, models=MODEL_ORDER):
    summaries = {
        model: load_repeated_cv_model_summary(model, dataset, params)
        for model in models
    }
    ranked, se, band, tie_break = rank_models_repeated(summaries, MODEL_ORDER)
    wins = compute_wins(summaries, MODEL_ORDER)

    for model, summary in summaries.items():
        summary["aggregate"]["wins"] = int(wins.get(model, 0))
        summary["wins"] = int(wins.get(model, 0))
        write_json(repeated_cv_model_summary_path(model, dataset, params), summary)

    protocol = summaries[ranked[0][0]]["protocol"]
    payload = {
        "dataset": dataset,
        "split_tag": split_tag(params),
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
    write_json(repeated_cv_summary_path(dataset, params), payload)
    return ranked, se, band, tie_break


def shap_stage(dataset, params):
    top_path = repeated_cv_summary_path(dataset, params)
    if top_path.exists():
        model_key = read_json(top_path)["winner"]
    else:
        ranked, _, _, _ = compare_stage(dataset, params)
        model_key = ranked[0][0]

    train_df, test_df, features, meta = load_split(dataset, params)

    stem = Path(dataset).stem
    shap_dir = shap_output_dir(dataset, params)
    paths = {
        "values": shap_dir / f"{stem}_{model_key}_shap_values.csv",
        "type_ranking": shap_dir / f"{stem}_{model_key}_shap_distress_type_ranking.csv",
        "meta": shap_dir / f"{stem}_{model_key}_shap_meta.json",
        "type_plot": figure_path(
            f"06_shap_distress_type_importance_{model_key}.png", dataset, params
        ),
        "engineered_ranking": shap_dir / f"{stem}_{model_key}_shap_engineered_ranking.csv",
    }

    if all(path.exists() for path in paths.values()):
        shap_meta = read_json(paths["meta"])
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

    test_features = test_df[features].to_numpy(dtype="float32")
    test_pci = test_df[PCI].to_numpy(dtype="float32")
    test_road_info = test_df[[ROAD_ID, *METADATA]].reset_index(drop=True)

    result = explain_model(
        model_key, dataset, params,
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
        result, type_ranking, values_table, dataset=dataset, params=params,
        engineered=engineered,
    )
    return {
        "result": result,
        "type_ranking": type_ranking,
        "engineered": engineered,
        "values_table": values_table,
        "paths": paths,
    }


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
    parser.add_argument("--tune-iter", type=int, default=20)
    parser.add_argument("--stage", choices=["split", "models", "shap", "all"], default="all")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.models = [model.strip().lower() for model in args.models.split(",") if model.strip()]
    unknown = [model for model in args.models if model not in MODEL_NAMES]
    if unknown:
        raise SystemExit(f"Model tidak dikenal: {unknown}")

    params = split_params_from_args(args)
    torch.set_num_threads(max(1, args.threads))

    print(
        f"Mulai | stage={args.stage} | models={','.join(args.models)} | "
        f"folds={args.folds} | repeats={args.repeats} | threads={args.threads}"
    )

    if args.stage == "split":
        print(ensure_split(args.dataset, params)["summary"])
        print("Stage split selesai.")
        return 0

    print(ensure_split(args.dataset, params)["summary"])

    if args.stage in ("models", "all"):
        for model in args.models:
            run_model_stage(
                model, args.dataset, params,
                folds_n=args.folds, repeats_n=args.repeats, seed=args.seed,
                tune_iter=args.tune_iter, threads=args.threads,
            )
        compare_stage(args.dataset, params, tuple(args.models))

    if args.stage in ("shap", "all"):
        shap_stage(args.dataset, params)

    print("Pipeline selesai.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
