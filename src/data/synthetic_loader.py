"""Synthetic data generator for testing without MIT-BIH data."""


from typing import Tuple, Optional
import numpy as np
import pandas as pd


def generate_synthetic_ecg(
    n_records: int = 10,
    n_samples: int = 65000,
    seed: int = 42
) -> dict:
    """Generate synthetic ECG-like data for testing.

    This creates synthetic signals that mimic the structure of
    MIT-BIH recordings without requiring the actual database.

    Args:
        n_records: Number of synthetic records to generate.
        n_samples: Number of samples per record.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with 'records_data' structure matching MITBIHLoader.
    """
    np.random.seed(seed)

    records_data = {
        'signals': [],
        'annotations': [],
        'patient_ids': [],
        'record_names': [],
    }

    # AAMI classes with typical frequencies
    symbols = ['N', 'N', 'N', 'N', 'N', 'L', 'R', 'A', 'V', 'F', 'Q']

    for i in range(n_records):
        patient_id = 100 + i

        # Generate synthetic ECG signal
        t = np.linspace(0, n_samples / 360, n_samples)

        # Baseline wander (low frequency)
        baseline = 0.1 * np.sin(2 * np.pi * 0.5 * t)

        # Respiration effect
        respiration = 0.05 * np.sin(2 * np.pi * 0.25 * t)

        # Main heart rate (60-100 BPM)
        hr_series = 75 + 10 * np.sin(2 * np.pi * 0.15 * t)
        avg_hr = np.mean(hr_series)
        rr_interval = int(360 * 60 / avg_hr)

        # Generate QRS complex-like peaks
        signal = np.random.randn(n_samples) * 0.05 + 0.1

        # Add peaks at regular intervals
        peak_locations = []
        for j in range(100, n_samples - 100, rr_interval):
            if j + 30 < n_samples:
                # Add QRS-like spike
                signal[j:j+30] += np.exp(-np.linspace(0, 5, 30)) * 2.0
                peak_locations.append(j)

        # Add random P and T waves
        for _ in range(30):
            loc = np.random.randint(100, n_samples - 100)
            signal[loc:loc+20] += 0.3 * np.exp(-np.linspace(0, 3, 20))

        # Combine all components
        signal = signal + baseline + respiration

        # Create mock record object
        class MockRecord:
            def __init__(self, p_signal):
                self.p_signal = p_signal

        mock_record = MockRecord(signal)

        # Create annotations
        np.random.seed(seed + i)
        # Generate ~30 annotations per record: mix of R-peak locations + random extras
        n_annotations = len(peak_locations) + np.random.randint(0, 30)
        # Sample random annotation locations uniformly from the full signal
        all_candidates = np.setdiff1d(np.arange(100, n_samples-100), peak_locations)
        if len(all_candidates) < n_annotations - len(peak_locations):
            extra = np.random.choice(all_candidates, size=len(all_candidates), replace=False)
        else:
            extra = np.random.choice(all_candidates, size=n_annotations - len(peak_locations), replace=False)
        ann_samples = np.concatenate([peak_locations, extra])
        ann_samples = np.sort(ann_samples)[:n_annotations]

        class MockAnnotation:
            def __init__(self, sample, symbol):
                self.sample = sample
                self.symbol = symbol

        # Assign random symbols
        ann_symbols = np.random.choice(symbols, size=len(ann_samples))
        mock_annotation = MockAnnotation(ann_samples, ann_symbols)

        records_data['signals'].append(mock_record)
        records_data['annotations'].append(mock_annotation)
        records_data['patient_ids'].append(patient_id)
        records_data['record_names'].append(str(patient_id))

    return {'records_data': records_data}


def create_test_dataset(
    n_beats: int = 1000,
    n_patients: int = 20,
    beat_length: int = 300,
    seed: int = 42
) -> pd.DataFrame:
    """Create a test DataFrame with synthetic heartbeat data.

    Args:
        n_beats: Total number of beats.
        n_patients: Number of patients.
        beat_length: Length of each beat signal.
        seed: Random seed.

    Returns:
        DataFrame with columns: ['signal', 'label', 'patient_id', 'record_name']
    """
    np.random.seed(seed)

    labels = ['N', 'S', 'V', 'F', 'Q']
    patient_ids = np.random.randint(100, 100 + n_patients, size=n_beats)
    record_names = [f'{pid}' for pid in patient_ids]

    data = {
        'signal': [np.random.randn(beat_length).astype(np.float32) for _ in range(n_beats)],
        'label': np.random.choice(labels, size=n_beats),
        'patient_id': patient_ids,
        'record_name': record_names,
    }

    return pd.DataFrame(data)