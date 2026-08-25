"""Evaluation utilities for the RetinaSafe research models.

    python -m Backend.evaluation.evaluate_classification --model <path>
    python -m Backend.evaluation.evaluate_segmentation --model <path> --task vessels
    python -m Backend.evaluation.external_validation --model <path>

The metric helpers are plain NumPy so they can be unit tested without loading a
deep learning framework; only the CLI entry points import TensorFlow.
"""
