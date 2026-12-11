"""Dua root yang dipakai pipeline.

SOURCE_ROOT adalah lokasi kode dan dataset mentah (.xlsx). RUN_ROOT adalah
lokasi seluruh artefak hasil. Keduanya sama untuk CLI, tetapi notebook
mengarahkan RUN_ROOT ke subfolder sendiri lewat env PCI_ML_RUN_ROOT sehingga
manifest dan artefak notebook tidak pernah bertabrakan dengan CLI.
"""

import os
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(os.environ.get("PCI_ML_RUN_ROOT", str(SOURCE_ROOT))).resolve()

SOURCE_DATA_DIR = SOURCE_ROOT / "datasets"
RUN_DATA_DIR = RUN_ROOT / "datasets"
RUN_OUTPUTS_DIR = RUN_ROOT / "outputs"
RUN_MODELS_DIR = RUN_ROOT / "models"
