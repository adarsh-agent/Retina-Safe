"""Training entry points for the RetinaSafe research models.

Every script in this package is standalone and CLI driven::

    python -m Backend.training.train_dr_classifier --epochs 10
    python -m Backend.training.train_lesion_model --lesion hard_exudates
    python -m Backend.training.train_vessel_model

They read the datasets indexed by ``Backend.datasets`` from the git-ignored
``data/`` folder and write artefacts to ``Backend/models_research/``. No script
runs at import time, so nothing trains until it is invoked explicitly.
"""
