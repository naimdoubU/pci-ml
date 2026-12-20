"""Repeated stratified group cross-validation utilities.

Modul ini sengaja tidak bergantung pada StratifiedGroupKFold karena pada
dataset ini random_state scikit-learn tidak menghasilkan partisi yang berbeda.
Splitter di sini melakukan randomisasi pada level jalan, lalu menyeimbangkan
ukuran fold dan proporsi bin PCI dengan local search.
"""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict

DEFAULT_BIN_EDGES = [-1, 20, 40, 60, 80, 99.999, 101]
DEFAULT_BIN_LABELS = ["0-20", "20-40", "40-60", "60-80", "80-100", "100"]


def score_prediction(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
    }


def mean_fold_mae(actual, predicted, folds):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    return float(
        np.mean(
            [
                score_prediction(actual[valid_idx], predicted[valid_idx])["mae"]
                for _, valid_idx in folds
            ]
        )
    )


def best_sklearn_candidate(
    make_estimator, candidates, features, target, seed, cv, on_progress=None
):
    best_mae, best_params, best_oof = float("inf"), None, None

    for i, params in enumerate(candidates, 1):
        if on_progress:
            on_progress(i)
        estimator = make_estimator(params, seed)
        oof = np.clip(
            cross_val_predict(estimator, features, target, cv=cv, n_jobs=-1), 0.0, 100.0
        )
        mae = mean_fold_mae(target, oof, cv)

        if mae < best_mae:
            best_mae, best_params, best_oof = mae, params, oof

    return best_mae, best_params, best_oof


def pci_bins(values, bin_edges=DEFAULT_BIN_EDGES):
    """Kembalikan indeks bin PCI (0..5) untuk setiap nilai."""
    return pd.cut(
        pd.Series(np.asarray(values, dtype=float)),
        bins=list(bin_edges),
        labels=False,
        include_lowest=True,
    ).to_numpy(dtype=int)


def _road_statistics(target, groups, bin_edges):
    groups = np.asarray(groups)
    target = np.asarray(target, dtype=float)
    bins = pci_bins(target, bin_edges)
    n_bins = len(bin_edges) - 1

    roads = np.unique(groups)
    road_index = {}
    road_n = {}
    road_counts = {}
    for road in roads:
        idx = np.flatnonzero(groups == road)
        road_index[road] = idx
        road_n[road] = int(len(idx))
        road_counts[road] = np.bincount(bins[idx], minlength=n_bins).astype(float)

    return roads, road_index, road_n, road_counts, bins


def _initial_assignment(roads, road_n, n_splits, rng):
    order = rng.permutation(len(roads))
    assignment = np.full(len(roads), -1, dtype=int)
    fold_rows = np.zeros(n_splits, dtype=float)

    for road_pos in order:
        fold = int(np.argmin(fold_rows))
        assignment[road_pos] = fold
        fold_rows[fold] += road_n[roads[road_pos]]

    return assignment


def _loss(
    assignment,
    roads,
    road_n,
    road_counts,
    n_splits,
    target_counts,
    target_rows,
    size_weight,
):
    fold_counts = np.zeros((n_splits, len(target_counts)), dtype=float)
    fold_rows = np.zeros(n_splits, dtype=float)

    for pos, fold in enumerate(assignment):
        fold_counts[fold] += road_counts[roads[pos]]
        fold_rows[fold] += road_n[roads[pos]]

    bin_term = np.sum(((fold_counts - target_counts) / target_counts) ** 2)
    row_term = size_weight * np.sum(((fold_rows - target_rows) / target_rows) ** 2)
    return float(bin_term + row_term)


def _local_search(
    assignment,
    roads,
    road_n,
    road_counts,
    n_splits,
    target_counts,
    target_rows,
    size_weight,
    rng,
    max_iter=20000,
    patience=2000,
):
    assignment = assignment.copy()
    current = _loss(
        assignment,
        roads,
        road_n,
        road_counts,
        n_splits,
        target_counts,
        target_rows,
        size_weight,
    )
    no_improvement = 0

    min_roads = max(1, min(3, len(roads) // n_splits))

    for _ in range(max_iter):
        if rng.random() < 0.30:
            # Pindahkan satu jalan ke fold lain.
            road_pos = int(rng.integers(len(roads)))
            old_fold = int(assignment[road_pos])
            new_fold = int(rng.integers(n_splits))
            if new_fold == old_fold:
                continue
            if int(np.sum(assignment == old_fold)) <= min_roads:
                continue

            assignment[road_pos] = new_fold
            candidate = _loss(
                assignment,
                roads,
                road_n,
                road_counts,
                n_splits,
                target_counts,
                target_rows,
                size_weight,
            )
            if candidate < current - 1e-12:
                current = candidate
                no_improvement = 0
            else:
                assignment[road_pos] = old_fold
                no_improvement += 1
        else:
            # Tukar dua jalan dari fold berbeda.
            a, b = rng.choice(len(roads), size=2, replace=False)
            fold_a, fold_b = int(assignment[a]), int(assignment[b])
            if fold_a == fold_b:
                continue

            assignment[a], assignment[b] = fold_b, fold_a
            candidate = _loss(
                assignment,
                roads,
                road_n,
                road_counts,
                n_splits,
                target_counts,
                target_rows,
                size_weight,
            )
            if candidate < current - 1e-12:
                current = candidate
                no_improvement = 0
            else:
                assignment[a], assignment[b] = fold_a, fold_b
                no_improvement += 1

        if no_improvement >= patience:
            break

    return assignment, current


def _repeat_key(folds, n_splits):
    return tuple(
        sorted(tuple(sorted(folds[fold]["valid_roads"])) for fold in range(n_splits))
    )


def make_repeated_stratified_group_folds(
    df,
    target,
    groups,
    n_splits=5,
    n_repeats=10,
    seed=42,
    bin_edges=DEFAULT_BIN_EDGES,
    size_weight=10.0,
    max_iter=20000,
):
    """Buat partisi repeated stratified group.

    Setiap repeat mempartisi seluruh jalan ke n_splits fold. Setiap jalan
    menjadi bagian validation tepat satu kali per repeat. Partisi antar-repeat
    dipaksa berbeda dengan membandingkan himpunan fold.
    """
    if n_splits < 2:
        raise ValueError("n_splits minimal 2")
    if n_repeats < 1:
        raise ValueError("n_repeats minimal 1")

    target = np.asarray(target, dtype=float)
    groups = np.asarray(groups)
    if len(df) != len(target) or len(df) != len(groups):
        raise ValueError("Panjang df, target, dan groups harus sama")

    roads, road_index, road_n, road_counts, bins = _road_statistics(
        target, groups, bin_edges
    )
    if len(roads) < n_splits:
        raise ValueError(
            f"Jumlah jalan ({len(roads)}) lebih kecil dari n_splits ({n_splits})"
        )

    n_bins = len(bin_edges) - 1
    total_rows = len(df)
    target_rows = total_rows / n_splits
    target_counts = np.bincount(bins, minlength=n_bins).astype(float) / n_splits

    repeats = []
    seen = set()

    for repeat in range(1, n_repeats + 1):
        accepted = None
        for attempt in range(5):
            rng = np.random.default_rng(seed + repeat * 1000 + attempt)
            assignment = _initial_assignment(roads, road_n, n_splits, rng)
            assignment, loss = _local_search(
                assignment,
                roads,
                road_n,
                road_counts,
                n_splits,
                target_counts,
                target_rows,
                size_weight,
                rng,
                max_iter=max_iter,
            )

            folds = []
            for fold in range(n_splits):
                valid_roads = sorted(roads[assignment == fold].tolist())
                if not valid_roads:
                    raise RuntimeError(f"Fold {fold + 1} kosong pada repeat {repeat}")

                valid_idx = np.concatenate([road_index[road] for road in valid_roads])
                valid_idx.sort()
                train_idx = np.setdiff1d(
                    np.arange(total_rows), valid_idx, assume_unique=True
                )

                fold_counts = np.zeros(n_bins, dtype=int)
                for road in valid_roads:
                    fold_counts += road_counts[road].astype(int)

                folds.append(
                    {
                        "fold": fold + 1,
                        "valid_roads": valid_roads,
                        "valid_idx": valid_idx,
                        "train_idx": train_idx,
                        "n_valid": int(len(valid_idx)),
                        "n_train": int(len(train_idx)),
                        "bin_counts": fold_counts.tolist(),
                    }
                )

            key = _repeat_key(folds, n_splits)
            if key not in seen:
                accepted = (folds, loss, int(rng.integers(1_000_000)))
                seen.add(key)
                break

        if accepted is None:
            raise RuntimeError(
                f"Gagal membuat partisi berbeda untuk repeat {repeat} setelah 5 percobaan"
            )

        folds, loss, repeat_seed = accepted
        repeats.append(
            {
                "repeat": repeat,
                "seed": repeat_seed,
                "loss": float(loss),
                "folds": folds,
            }
        )

    _validate_repeats(repeats, roads, len(df))
    return repeats


def _validate_repeats(repeats, roads, total_rows):
    expected = set(roads.tolist())

    for repeat in repeats:
        seen_roads = set()
        for fold in repeat["folds"]:
            valid = set(fold["valid_roads"])
            if seen_roads & valid:
                raise AssertionError(
                    f"Jalan muncul lebih dari sekali pada repeat {repeat['repeat']}"
                )
            seen_roads |= valid
            if len(valid) == 0:
                raise AssertionError("Fold kosong")
            if len(fold["valid_idx"]) == 0:
                raise AssertionError("Fold tanpa baris validasi")

        if seen_roads != expected:
            raise AssertionError(
                f"Repeat {repeat['repeat']} tidak mencakup seluruh jalan"
            )

        covered = np.concatenate([fold["valid_idx"] for fold in repeat["folds"]])
        if len(covered) != total_rows or len(np.unique(covered)) != total_rows:
            raise AssertionError(
                f"Repeat {repeat['repeat']} tidak mencakup seluruh baris tepat sekali"
            )


def folds_to_dataframe(repeats, target, groups, bin_edges=DEFAULT_BIN_EDGES):
    """Tabel audit: satu baris per jalan per repeat."""
    _, _, road_n, road_counts, _ = _road_statistics(target, groups, bin_edges)

    rows = []
    for repeat in repeats:
        for fold in repeat["folds"]:
            for road in fold["valid_roads"]:
                row = {
                    "repeat": repeat["repeat"],
                    "fold": fold["fold"],
                    "road_id": road,
                    "n_rows": road_n[road],
                }
                for i, count in enumerate(road_counts[road]):
                    row[f"bin_{i}"] = int(count)
                rows.append(row)

    return pd.DataFrame(rows)


def per_bin_metrics(
    actual, predicted, bin_edges=DEFAULT_BIN_EDGES, bin_labels=DEFAULT_BIN_LABELS
):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    bins = pci_bins(actual, bin_edges)

    result = {}
    for i, label in enumerate(bin_labels):
        mask = bins == i
        if not mask.any():
            continue
        score = score_prediction(actual[mask], predicted[mask])
        result[label] = {
            "n": int(mask.sum()),
            **{key: float(value) for key, value in score.items()},
        }
    return result


def per_road_metrics(actual, predicted, roads):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    roads = np.asarray(roads)

    result = {}
    for road in np.unique(roads):
        mask = roads == road
        score = score_prediction(actual[mask], predicted[mask])
        result[str(road)] = {
            "n": int(mask.sum()),
            **{key: float(value) for key, value in score.items()},
        }
    return result


def aggregate_repeat_metrics(repeats_df):
    """Agregasi metrik per repeat menjadi mean/SD/CI95."""
    repeats_df = repeats_df.sort_values("repeat").reset_index(drop=True)
    n = len(repeats_df)
    if n == 0:
        raise ValueError("Tidak ada repeat yang selesai")

    def stats(column):
        values = repeats_df[column].to_numpy(dtype=float)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n > 0 else 0.0
        return mean, sd, se

    mae_mean, mae_sd, mae_se = stats("mae")
    rmse_mean, rmse_sd, _ = stats("rmse")
    r2_mean, r2_sd, _ = stats("r2")

    return {
        "n_repeats": int(n),
        "mae_mean": mae_mean,
        "mae_sd": mae_sd,
        "mae_se": mae_se,
        "mae_ci95": [mae_mean - 1.96 * mae_se, mae_mean + 1.96 * mae_se],
        "rmse_mean": rmse_mean,
        "rmse_sd": rmse_sd,
        "r2_mean": r2_mean,
        "r2_sd": r2_sd,
    }


def compute_wins(summaries, model_order=("rf", "xgb", "ann")):
    """Hitung jumlah repeat di mana tiap model punya MAE terendah."""
    models = [model for model in model_order if model in summaries]
    wins = {model: 0 for model in models}

    by_repeat = {}
    for model in models:
        for row in summaries[model]["repeats"]:
            by_repeat.setdefault(int(row["repeat"]), {})[model] = float(row["mae"])

    for values in by_repeat.values():
        if not values:
            continue
        winner = min(values, key=lambda name: values[name])
        wins[winner] += 1

    return wins


def rank_models_repeated(summaries, model_order=("rf", "xgb", "ann"), wins=None):
    """Ranking berdasarkan mean MAE per repeat dengan 1-SE rule.

    Test metrics tidak dipakai di sini.
    """
    if not summaries:
        raise ValueError("Tidak ada summary model")

    if wins is None:
        wins = compute_wins(summaries, model_order=model_order)
    models = list(summaries)

    best = min(models, key=lambda name: summaries[name]["aggregate"]["mae_mean"])
    best_agg = summaries[best]["aggregate"]
    se = float(best_agg["mae_se"])
    band = float(best_agg["mae_mean"] + se)

    tied = [name for name in models if summaries[name]["aggregate"]["mae_mean"] <= band]

    def tie_key(name):
        agg = summaries[name]["aggregate"]
        order = model_order.index(name) if name in model_order else len(model_order)
        return (agg["rmse_mean"], -int(wins.get(name, 0)), order)

    winner = min(tied, key=tie_key)
    rest = sorted(
        (name for name in models if name != winner),
        key=lambda name: (
            summaries[name]["aggregate"]["mae_mean"],
            summaries[name]["aggregate"]["rmse_mean"],
        ),
    )

    ranked = [(name, summaries[name]) for name in (winner, *rest)]
    return ranked, se, band, len(tied) > 1
