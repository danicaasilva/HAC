"""Visualization utilities for ECG analysis.

This module provides tools for model evaluation visualization
and explainability using Grad-CAM.

Key components:
    - ECGEvaluator: Compute and visualize evaluation metrics
    - GradCAM1D: 1D Grad-CAM for ECG explainability
    - Plotting utilities for confusion matrices, ROC curves, etc.
"""

from .gradcam import GradCAM1D, generate_class_activation_map
from .evaluation import (
    ECGEvaluator,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_macro_metrics
)

__all__ = [
    'ECGEvaluator',
    'GradCAM1D',
    'generate_class_activation_map',
    'plot_confusion_matrix',
    'plot_roc_curves',
    'plot_macro_metrics',
]