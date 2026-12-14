"""Data loading and preprocessing module.

This module provides tools for loading, preprocessing, and segmenting
ECG signals from the MIT-BIH Arrhythmia Database.

Key components:
    - MITBIHLoader: Load and parse MIT-BIH database records
    - ECGPreprocessor: Filter and normalize ECG signals
    - HeartbeatSegmenter: Extract individual beats from signals
    - PatientIndependentSplitter: Split data without patient overlap
"""

from .loader import MITBIHLoader
from .processor import ECGPreprocessor
from .segmenter import HeartbeatSegmenter, create_heartbeat_dataset, Heartbeat
from .splitter import PatientIndependentSplitter, compute_class_weights
from .synthetic_loader import generate_synthetic_ecg, create_test_dataset

__all__ = [
    'MITBIHLoader',
    'ECGPreprocessor',
    'HeartbeatSegmenter',
    'create_heartbeat_dataset',
    'Heartbeat',
    'PatientIndependentSplitter',
    'compute_class_weights',
    'generate_synthetic_ecg',
    'create_test_dataset',
]