import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from pci_ml.paths import now_str, source_dataset_path, split_dir, write_json

PCI, ROAD_ID, AREA = "PCI", "ROAD_ID", "SEGMENT_AREA"
METADATA = ["ROAD_NAME", "SEGMENT_ID"]

LEVEL_SUFFIXES = {"TOTAL_L": "_L", "TOTAL_M": "_M", "TOTAL_H": "_H"}
# Fitur agregat (rekayasa) berbasis ASTM D6433: total densitas dan total per severity.
# BUKAN fitur DV/TDV/CDV.
ENGINEERED_FEATURES = ["TOTAL_DENSITY", *LEVEL_SUFFIXES]

FEATURE_SET_BASELINE = "baseline"
FEATURE_SET_ENGINEERED = "engineered"
FEATURE_SET_CHOICES = (FEATURE_SET_BASELINE, FEATURE_SET_ENGINEERED)
FEATURE_SET_LABELS = {
    FEATURE_SET_BASELINE: "Skenario 1 (Baseline — 55 fitur)",
    FEATURE_SET_ENGINEERED: "Skenario 2 (Rekayasa Fitur Berbasis ASTM — 59 fitur)",
}
RAW_FEATURES = [
    "GATOR_CRACK_L", "GATOR_CRACK_M", "GATOR_CRACK_H",
    "BLEEDING_L", "BLEEDING_M", "BLEEDING_H",
    "BLOCK_CRACK_L", "BLOCK_CRACK_M", "BLOCK_CRACK_H",
    "BUMPS_SAGS_L", "BUMPS_SAGS_M", "BUMPS_SAGS_H",
    "CORRUGATION_L", "CORRUGATION_M", "CORRUGATION_H",
    "DEPRESSION_L", "DEPRESSION_M", "DEPRESSION_H",
    "EDGE_CRACK_L", "EDGE_CRACK_M", "EDGE_CRACK_H",
    "JOINT_REFL_L", "JOINT_REFL_M", "JOINT_REFL_H",
    "LANE_SHOULDER_L", "LANE_SHOULDER_M", "LANE_SHOULDER_H",
    "LT_CRACK_L", "LT_CRACK_M", "LT_CRACK_H",
    "PATCHING_L", "PATCHING_M", "PATCHING_H",
    "POLISH_AGG",
    "POTHOLES_L", "POTHOLES_M", "POTHOLES_H",
    "RAILROAD_L", "RAILROAD_M", "RAILROAD_H",
    "RUTTING_L", "RUTTING_M", "RUTTING_H",
    "SHOVING_L", "SHOVING_M", "SHOVING_H",
    "SLIPPAGE_CRACK_L", "SLIPPAGE_CRACK_M", "SLIPPAGE_CRACK_H",
    "SWELL_L", "SWELL_M", "SWELL_H",
    "RAVELING_L", "RAVELING_M", "RAVELING_H",
]
ASTM_DISTRESS_CODES = {
    1: "GATOR_CRACK",
    2: "BLEEDING",
    3: "BLOCK_CRACK",
    4: "BUMPS_SAGS",
    5: "CORRUGATION",
    6: "DEPRESSION",
    7: "EDGE_CRACK",
    8: "JOINT_REFL",
    9: "LANE_SHOULDER",
    10: "LT_CRACK",
    11: "PATCHING",
    12: "POLISH_AGG",
    13: "POTHOLES",
    14: "RAILROAD",
    15: "RUTTING",
    16: "SHOVING",
    17: "SLIPPAGE_CRACK",
    18: "SWELL",
    19: "RAVELING",
}
ASTM_CODE_PATTERN = re.compile(r"^0*([1-9]|1[0-9])(?:_?([LMH]))?$")


def load_data(filename):
    return pd.read_excel(source_dataset_path(filename))


def normalize_distress_columns(df):
    raw_set = set(RAW_FEATURES)
    rename_map = {}
    sources_by_target = {}

    for col in df.columns:
        name = str(col).strip()
        target = None
        if name in raw_set:
            target = name
        else:
            match = ASTM_CODE_PATTERN.match(name.upper())
            if match:
                num = int(match.group(1))
                sev = match.group(2)
                if num == 12 and sev is None:
                    target = ASTM_DISTRESS_CODES[12]
                elif num != 12 and sev is not None:
                    target = f"{ASTM_DISTRESS_CODES[num]}_{sev}"

        if target is not None:
            sources_by_target.setdefault(target, []).append(col)
            if col != target:
                rename_map[col] = target

    conflicts = {
        target: cols
        for target, cols in sources_by_target.items()
        if len(cols) > 1
    }
    if conflicts:
        details = ", ".join(f"{t} <- {c}" for t, c in conflicts.items())
        raise ValueError(f"Konflik kolom kerusakan ganda: {details}")

    if not rename_map:
        return df, rename_map
    return df.rename(columns=rename_map), rename_map


def clean_data(df):
    df, _ = normalize_distress_columns(df)
    excluded = {PCI, ROAD_ID, AREA, *METADATA}
    features = [c for c in df.columns if c not in excluded]

    df = df.drop_duplicates().dropna(subset=[PCI, AREA])
    df = df[df[AREA] > 0].copy()

    df[PCI] = df[PCI].clip(lower=0, upper=100)
    df[features] = df[features].fillna(0)
    return df, features


def to_density(df, features):
    df = df.copy()
    df[features] = df[features].div(df[AREA], axis=0).clip(lower=0, upper=1)
    df = df.drop(columns=[AREA])
    return df, features


def normalize_feature_set(feature_set):
    value = str(feature_set).strip().lower()
    if value not in FEATURE_SET_CHOICES:
        raise ValueError(
            f"feature_set tidak dikenal: {feature_set}. Pilihan: {list(FEATURE_SET_CHOICES)}"
        )
    return value


def model_feature_names(feature_set):
    feature_set = normalize_feature_set(feature_set)
    if feature_set == FEATURE_SET_BASELINE:
        return list(RAW_FEATURES)
    return [*RAW_FEATURES, *ENGINEERED_FEATURES]


def engineer_features(df, features, feature_set=FEATURE_SET_ENGINEERED):
    """Bangun fitur model.

    - baseline: hanya RAW_FEATURES (densitas ASTM D6433 Pasal 9.1-9.2).
    - engineered: RAW_FEATURES + agregat ASTM (TOTAL_DENSITY/TOTAL_L/M/H).
      Tidak memakai DV/TDV/CDV.
    """
    feature_set = normalize_feature_set(feature_set)
    df = df.copy()
    density = df[features].astype("float32")

    if feature_set == FEATURE_SET_BASELINE:
        ordered = [c for c in df.columns if c not in ENGINEERED_FEATURES and c != PCI]
        return df[ordered + [PCI]], list(features)

    # Agregat densitas (Pasal 9.5.5.1) dan total per severity.
    df["TOTAL_DENSITY"] = density.sum(axis=1).astype("float32")
    for name, suffix in LEVEL_SUFFIXES.items():
        cols = [c for c in features if c.endswith(suffix)]
        if not cols:
            raise ValueError(f"Tidak ada kolom berakhiran '{suffix}' untuk {name}")
        df[name] = density[cols].sum(axis=1).astype("float32")

    ordered = [c for c in df.columns if c not in ENGINEERED_FEATURES and c != PCI]
    df = df[[*ordered, *ENGINEERED_FEATURES, PCI]]
    return df, [*features, *ENGINEERED_FEATURES]


def prepare_data(filename, feature_set=FEATURE_SET_ENGINEERED):
    df = load_data(filename)
    df, features = clean_data(df)
    df, features = to_density(df, features)
    df, features = engineer_features(df, features, feature_set=feature_set)
    return df, features


class DataSplit:
    def __init__(self, df, features, config):
        self.df = df
        self.features = features
        self.config = config

        self.n_seed = int(config.n_seed)
        self.test_size = config.test_size
        self.tol = config.share_tol
        self.pci_min = config.pci_min

        # variabel untuk kriteria seed: tabel boolean untuk fitur = 0; nilai_pci
        self._nonzero = (df[features] != 0).to_numpy()
        self._pci = df[PCI].to_numpy()

    # Search seed
    def _try_seed(self, seed):
        """Return (gap, train_idx, test_idx), or None if the seed fails a rule."""
        gss = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=seed)
        train_idx, test_idx = next(gss.split(self.df, groups=self.df[ROAD_ID]))

        # Kriteria 1: test, train = 80%, 20% (dengan toleransi 1%)
        share = len(test_idx) / len(self.df)
        if not (self.test_size - self.tol) <= share <= (self.test_size + self.tol):
            return None

        # Kriteria 2: tidak ada fitur yang hanya muncul di test
        only_in_test = ~self._nonzero[train_idx].any(axis=0) & self._nonzero[
            test_idx
        ].any(axis=0)
        if only_in_test.any():
            return None

        # Kriteria 3: nilai target ekstrim, test harus punya jalan dengan PCI = 0
        y_train, y_test = self._pci[train_idx], self._pci[test_idx]
        if y_test.min() > self.pci_min:
            return None

        # Hitung gap sebagai deskripsi distribusi. Nilai ini tidak dipakai untuk
        # memilih seed, hanya disimpan di meta untuk pelaporan.
        gap = abs(y_train.mean() - y_test.mean()) + abs(
            y_train.std(ddof=1) - y_test.std(ddof=1)
        )
        return gap, train_idx, test_idx

    # Pilih seed valid pertama. Gap tidak lagi dipakai sebagai kriteria seleksi
    # agar split tidak condong ke data uji yang mudah.
    def search(self):
        for seed in range(self.n_seed):
            result = self._try_seed(seed)
            if result is not None:
                gap, train_idx, test_idx = result
                return train_idx, test_idx, seed, float(gap)

        raise ValueError("No seed passed the criteria.")

    # Save data yang dipisah
    def save(self, train_df, test_df, seed, gap):
        out_dir = split_dir(self.config)
        out_dir.mkdir(parents=True, exist_ok=True)

        train_df.to_csv(out_dir / "train.csv", index=False)
        test_df.to_csv(out_dir / "test.csv", index=False)

        meta = {
            "source_file": self.config.dataset,
            "params": self.config.split_params,
            "seed": int(seed),
            "gap": float(gap),
            "features": self.features,
            "raw_features": list(RAW_FEATURES),
            "engineered_features": list(ENGINEERED_FEATURES),
            "n_features": len(self.features),
            "n_train": len(train_df),
            "n_test": len(test_df),
            "created_at": now_str(),
        }
        write_json(out_dir / "meta.json", meta)
        return out_dir

    # Mulai fungsi splitter
    def run(self):
        train_idx, test_idx, seed, gap = self.search()
        train_df = self.df.iloc[train_idx].copy()
        test_df = self.df.iloc[test_idx].copy()
        out_dir = self.save(train_df, test_df, seed, gap)

        summary = (
            f"Seed used: {seed} (Gap: {gap:.4f})\n"
            f"Train: {len(train_df)} rows ({len(train_df) / len(self.df):.2%}) | "
            f"Test: {len(test_df)} rows ({len(test_df) / len(self.df):.2%})\n"
            f"Roads: {train_df[ROAD_ID].nunique()} train | {test_df[ROAD_ID].nunique()} test\n"
            f'Saved to: "{out_dir}"'
        )
        return {
            "train": train_df,
            "test": test_df,
            "features": self.features,
            "seed": seed,
            "gap": gap,
            "summary": summary,
        }
