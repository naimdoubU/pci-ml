from sklearn.model_selection import cross_val_predict
from xgboost import XGBRegressor

from pci_ml.cv import mean_fold_mae
from pci_ml.paths import ROOT_DIR, model_path
from pci_ml.ui import param_table

def make_xgb(params, seed, n_jobs=None):
    params = dict(params)
    params.pop("n_jobs", None)
    return XGBRegressor(**params, random_state=seed, n_jobs=n_jobs, verbosity=0)


# Hyperparameter tuning xgb
def best_xgb_candidate(candidates, features, target, seed, cv):
    best_mae, best_params, best_oof = float("inf"), None, None

    for params in candidates:
        model = make_xgb(params, seed)
        oof = cross_val_predict(model, features, target, cv=cv, n_jobs=-1)
        mae = mean_fold_mae(target, oof, cv)

        if mae < best_mae:
            best_mae, best_params, best_oof = mae, params, oof

    return best_mae, best_params, best_oof

# Save dan load model xgb
def xgb_path(filename, params):
    return model_path("xgb", filename, params)

def save_xgb(model, filename, params):
    path = xgb_path(filename, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
    print(f"Model        : {path.relative_to(ROOT_DIR).as_posix()}")
    return path

def load_xgb(filename, params):
    model = XGBRegressor()
    model.load_model(xgb_path(filename, params))
    return model

def predict_xgb(model, features):
    return model.predict(features)

# XGB hyperparameter table
XGB_PARAM_EXPLANATIONS = {
    "n_estimators": "Jumlah pohon boosting.",
    "max_depth": "Kedalaman maksimum tiap pohon.",
    "learning_rate": "Laju pembelajaran tiap iterasi boosting.",
    "subsample": "Fraksi data latih yang dipakai untuk tiap pohon.",
    "colsample_bytree": "Fraksi fitur yang dipertimbangkan di tiap pohon.",
    "min_child_weight": "Bobot sampel minimum agar sebuah node boleh dipecah.",
    "gamma": "Penurunan loss minimum agar sebuah node boleh dipecah.",
    "reg_lambda": "Regularisasi L2 pada bobot daun.",
}
