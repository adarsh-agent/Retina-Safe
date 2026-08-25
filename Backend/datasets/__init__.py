"""Dataset loaders for the public retinal datasets used by RetinaSafe.

Each module exposes a small, framework-agnostic API that only indexes files on
disk (image path + label / mask path). Nothing here downloads data: the raw
datasets must be placed manually under the repository level ``data/`` folder,
which is excluded from version control.

Expected layout::

    data/
      aptos/      # APTOS 2019 blindness detection (DR grading, 0-4)
      idrid/      # Indian Diabetic Retinopathy Image Dataset (lesion masks)
      drive/      # DRIVE (retinal vessel segmentation)
      messidor/   # Messidor-2 (external validation, DR grading)
"""

from .aptos import AptosDataset, AptosSample
from .drive import DriveDataset, DriveSample
from .idrid import IdridDataset, IdridSample, LESION_TYPES
from .messidor import MessidorDataset, MessidorSample

__all__ = [
    "AptosDataset",
    "AptosSample",
    "DriveDataset",
    "DriveSample",
    "IdridDataset",
    "IdridSample",
    "LESION_TYPES",
    "MessidorDataset",
    "MessidorSample",
]
