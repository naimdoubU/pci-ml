import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from pci_ml.cv import best_sklearn_candidate
from pci_ml.paths import model_path


def make_rf(params, seed, n_jobs=None):
    params = dict(params)
    params.pop("n_jobs", None)
    return RandomForestRegressor(**params, random_state=seed, n_jobs=n_jobs)


# Hyperparameter tuning rf
def best_rf_candidate(candidates, features, target, seed, cv, on_progress=None):
    return best_sklearn_candidate(
        make_rf, candidates, features, target, seed, cv, on_progress=on_progress
    )


# Save dan load model rf
def rf_path(config):
    return model_path("rf", config)


def save_rf(model, config):
    path = rf_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Kompresi zlib level 3: ukuran file turun sekitar 3 kali tanpa mengubah isi model
    joblib.dump(model, path, compress=3)
    return path


def load_rf(config):
    return joblib.load(rf_path(config))


def predict_rf(model, features):
    return np.clip(model.predict(features), 0.0, 100.0)


# RF hyperparameter table
RF_PARAM_EXPLANATIONS = {
    "n_estimators": "Jumlah pohon keputusan.",
    "max_depth": "Kedalaman maksimum tiap pohon.",
    "min_samples_split": "Jumlah sampel minimum agar sebuah node boleh dipecah.",
    "min_samples_leaf": "Jumlah sampel minimum di tiap daun.",
    "max_features": "Fraksi fitur yang dipertimbangkan di tiap pohon.",
    "max_samples": "Fraksi data latih yang dipakai untuk tiap pohon.",
}
