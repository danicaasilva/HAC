"""Training utilities for ECG classification.

This module provides training pipeline components for training
the 1D CNN model on ECG data.

Key components:
    - ECGTrainer: Handles model training with callbacks (TensorFlow)
    - PyTorchTrainer: Handles PyTorch model training (PyTorch)
    - TrainingPipeline: End-to-end training pipeline
"""

# Try importing TensorFlow-based trainer
try:
    from .trainer import ECGTrainer
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    ECGTrainer = None

# PyTorch trainer is always available
from .pytorch_trainer import PyTorchTrainer

__all__ = [
    'ECGTrainer',
    'PyTorchTrainer',
    'HAS_TENSORFLOW',
]