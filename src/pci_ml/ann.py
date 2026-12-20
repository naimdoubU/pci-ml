import copy

import numpy as np
import torch
from torch import nn

from pci_ml.cv import mean_fold_mae
from pci_ml.paths import model_path

# Model ANN hanya dilatih dan dijalankan di CPU
DEVICE = torch.device("cpu")

# Batas bawah variansi fitur agar normalisasi tidak meledak pada fitur langka
MIN_VARIANCE = 1e-2


# Bagi target PCI ke rata-rata dan standar deviasi data latih
# agar skala output jaringan tetap stabil; prediksi dikembalikan ke skala 0-100.
def _target_stats(target):
    target = np.asarray(target, dtype="float32")
    mean = float(target.mean())
    scale = float(target.std())
    return mean, scale if scale > 1e-6 else 1.0


# ANN: standardisasi fitur dan target ikut tersimpan bersama bobot model
class ANNRegressor(nn.Module):
    def __init__(self, params, mean, variance, target_mean, target_scale):
        super().__init__()

        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer(
            "scale", torch.as_tensor(np.sqrt(variance), dtype=torch.float32)
        )
        self.register_buffer(
            "target_mean", torch.as_tensor(target_mean, dtype=torch.float32)
        )
        self.register_buffer(
            "target_scale", torch.as_tensor(target_scale, dtype=torch.float32)
        )

        # Simpan arsitektur agar model bisa dimuat tanpa mengulang hyperparameter
        self.model_params = {
            "hidden_layers": list(params["hidden_layers"]),
            "activation": params["activation"],
            "dropout": float(params["dropout"]),
        }

        activation = {"relu": nn.ReLU, "tanh": nn.Tanh}[params["activation"]]
        layers = []
        n_input = len(mean)
        for units in params["hidden_layers"]:
            layers.append(nn.Linear(n_input, units))
            layers.append(activation())
            if params["dropout"] > 0:
                layers.append(nn.Dropout(params["dropout"]))
            n_input = units
        layers.append(nn.Linear(n_input, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network((x - self.mean) / self.scale).squeeze(-1)


# Bangun model ANN dari statistik data latih
def build_ann_model(params, features, target, seed):
    features = np.asarray(features, dtype="float32")
    mean = features.mean(axis=0)
    variance = np.maximum(features.var(axis=0), MIN_VARIANCE)
    target_mean, target_scale = _target_stats(target)

    torch.manual_seed(seed)
    return ANNRegressor(params, mean, variance, target_mean, target_scale).to(DEVICE)


# Satu epoch training: data diacak per batch
def _train_epoch(model, optimizer, x, y, batch_size, generator):
    model.train()
    order = torch.randperm(len(x), generator=generator)

    for start in range(0, len(x), batch_size):
        idx = order[start : start + batch_size]
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x[idx]), y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def _valid_loss(model, x, y):
    model.eval()
    return nn.functional.mse_loss(model(x), y).item()


# Latih model dengan early stopping, lalu kembalikan bobot terbaik
def fit_ann(
    model,
    params,
    features,
    target,
    seed,
    epochs,
    patience,
    valid_features,
    valid_target,
):
    features = np.asarray(features, dtype="float32")
    target = np.asarray(target, dtype="float32")

    x = torch.as_tensor(features, dtype=torch.float32, device=DEVICE)
    y = (
        torch.as_tensor(target, dtype=torch.float32, device=DEVICE) - model.target_mean
    ) / model.target_scale
    generator = torch.Generator().manual_seed(seed)

    # Data validasi terpisah untuk early stopping
    x_valid = torch.as_tensor(
        np.asarray(valid_features, dtype="float32"), dtype=torch.float32, device=DEVICE
    )
    y_valid = (
        torch.as_tensor(
            np.asarray(valid_target, dtype="float32"),
            dtype=torch.float32,
            device=DEVICE,
        )
        - model.target_mean
    ) / model.target_scale

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )

    best_loss, best_state, best_epoch, wait = float("inf"), None, 0, 0
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        _train_epoch(model, optimizer, x, y, params["batch_size"], generator)
        valid_loss = _valid_loss(model, x_valid, y_valid)

        if valid_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, wait = (
                valid_loss,
                copy.deepcopy(model.state_dict()),
                epoch,
                0,
            )
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.epochs_run = epochs_run
    model.best_epoch = best_epoch
    return model


# Hyperparameter tuning ann
def best_ann_candidate(
    candidates,
    features,
    target,
    seed,
    cv,
    epochs=200,
    patience=15,
    groups=None,
    on_progress=None,
):
    features = np.asarray(features)
    target = np.asarray(target)
    groups = None if groups is None else np.asarray(groups)
    best_mae, best_params, best_oof = float("inf"), None, None

    for i, params in enumerate(candidates, 1):
        if on_progress:
            on_progress(i)
        oof = np.zeros(len(target), dtype="float32")

        for train_idx, valid_idx in cv:
            fold_groups = None if groups is None else groups[train_idx]
            model = train_ann(
                params,
                features[train_idx],
                target[train_idx],
                seed,
                epochs=epochs,
                patience=patience,
                groups=fold_groups,
            )
            oof[valid_idx] = predict_ann(model, features[valid_idx])

        mae = mean_fold_mae(target, oof, cv)
        if mae < best_mae:
            best_mae, best_params, best_oof = mae, params, oof

        del model

    return best_mae, best_params, best_oof


def train_ann(
    params,
    features,
    target,
    seed,
    epochs=200,
    patience=15,
    validation_split=0.1,
    groups=None,
):
    features = np.asarray(features, dtype="float32")
    target = np.asarray(target, dtype="float32")

    # Early stopping memakai validation set terpisah. Jika groups diberikan,
    # validation dipilih pada level jalan agar tidak ada jalan yang bocor.
    validation_mode = "row"
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(features):
            raise ValueError("Panjang groups harus sama dengan jumlah baris fitur")

        unique_groups = np.unique(groups)
        rng = np.random.default_rng(seed)
        shuffled_groups = rng.permutation(unique_groups)
        n_valid_groups = max(1, int(round(len(unique_groups) * validation_split)))
        valid_groups = set(shuffled_groups[:n_valid_groups].tolist())
        valid_mask = np.array([group in valid_groups for group in groups])

        valid_idx = np.flatnonzero(valid_mask)
        train_idx = np.flatnonzero(~valid_mask)
        validation_mode = "group"

        if len(train_idx) < 2 or len(valid_idx) < 1:
            raise ValueError(
                "Split validasi per grup menghasilkan data latih atau validasi kosong"
            )
    else:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(features))
        n_valid = max(1, int(round(len(features) * validation_split)))
        valid_idx, train_idx = order[:n_valid], order[n_valid:]

    model = build_ann_model(params, features[train_idx], target[train_idx], seed)
    model = fit_ann(
        model,
        params,
        features[train_idx],
        target[train_idx],
        seed,
        epochs,
        patience,
        valid_features=features[valid_idx],
        valid_target=target[valid_idx],
    )

    # Simpan konfigurasi training agar model bisa direproduksi dari file saja
    model.training_params = {
        "learning_rate": float(params["learning_rate"]),
        "weight_decay": float(params["weight_decay"]),
        "batch_size": int(params["batch_size"]),
        "max_epochs": int(epochs),
        "patience": int(patience),
        "validation_split": float(validation_split),
        "validation_mode": validation_mode,
        "epochs_run": int(model.epochs_run),
        "best_epoch": int(model.best_epoch),
    }
    model.seed = int(seed)
    return model


# Save dan load model ann
def ann_path(config):
    return model_path("ann", config)


def save_ann(model, config, features):
    path = ann_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)

    feature_names = list(features)
    if len(feature_names) != len(model.mean):
        raise ValueError(
            f"Jumlah fitur ({len(feature_names)}) tidak cocok dengan model ({len(model.mean)})."
        )

    checkpoint = {
        "model_params": model.model_params,
        "training_params": model.training_params,
        "feature_names": feature_names,
        "seed": model.seed,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path)
    return path


def load_ann(config):
    checkpoint = torch.load(ann_path(config), map_location=DEVICE, weights_only=True)
    state_dict = checkpoint["state_dict"]

    model = ANNRegressor(
        checkpoint["model_params"],
        mean=state_dict["mean"].numpy(),
        variance=state_dict["scale"].numpy() ** 2,
        target_mean=state_dict["target_mean"].numpy(),
        target_scale=state_dict["target_scale"].numpy(),
    ).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    model.training_params = checkpoint["training_params"]
    model.feature_names = checkpoint["feature_names"]
    model.seed = checkpoint["seed"]
    return model


@torch.no_grad()
def predict_ann(model, features):
    model.eval()
    x = torch.as_tensor(
        np.asarray(features, dtype="float32"), dtype=torch.float32, device=DEVICE
    )
    predicted = model(x) * model.target_scale + model.target_mean
    return np.clip(predicted.cpu().numpy(), 0.0, 100.0)


# ANN hyperparameter table
ANN_PARAM_EXPLANATIONS = {
    "hidden_layers": "Jumlah dan ukuran neuron di tiap hidden layer.",
    "activation": "Fungsi aktivasi hidden layer.",
    "dropout": "Fraksi neuron yang dinonaktifkan saat training.",
    "learning_rate": "Laju pembelajaran optimizer Adam.",
    "weight_decay": "Regularisasi L2 pada bobot jaringan.",
    "batch_size": "Jumlah sampel per batch training.",
}
