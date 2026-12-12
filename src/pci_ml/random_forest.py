import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict

from pci_ml.cv import mean_fold_mae
from pci_ml.paths import ROOT_DIR, model_path
from pci_ml.ui import param_table

def make_rf(params, seed, n_jobs=None):
    params = dict(params)
    params.pop("n_jobs", None)
    return RandomForestRegressor(**params, random_state=seed, n_jobs=n_jobs)


# Hyperparameter tuning rf
def best_rf_candidate(candidates, features, target, seed, cv):
    best_mae, best_params, best_oof = float("inf"), None, None

    for params in candidates:
        forest = make_rf(params, seed)
        oof = cross_val_predict(forest, features, target, cv=cv, n_jobs=-1)
        mae = mean_fold_mae(target, oof, cv)

        if mae < best_mae:
            best_mae, best_params, best_oof = mae, params, oof

    return best_mae, best_params, best_oof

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
    return model.predict(features)

# RF hyperparameter table
RF_PARAM_EXPLANATIONS = {
    "n_estimators": "Jumlah pohon keputusan.",
    "max_depth": "Kedalaman maksimum tiap pohon.",
    "min_samples_split": "Jumlah sampel minimum agar sebuah node boleh dipecah.",
    "min_samples_leaf": "Jumlah sampel minimum di tiap daun.",
    "max_features": "Fraksi fitur yang dipertimbangkan di tiap pohon.",
    "max_samples": "Fraksi data latih yang dipakai untuk tiap pohon.",
}
