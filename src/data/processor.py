"""ECG signal preprocessing utilities."""


from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from scipy import signal
import pandas as pd


class ECGPreprocessor:
    """Preprocessor for ECG signals.

    Handles filtering, normalization, and feature extraction for ECG data.

    Attributes:
        sampling_rate: Sampling rate of the ECG signals (default: 360 Hz).
        filter_order: Order of the Butterworth filter.
    """

    def __init__(self, sampling_rate: int = 360, filter_order: int = 4):
        """Initialize the preprocessor.

        Args:
            sampling_rate: Sampling rate in Hz.
            filter_order: Order of the Butterworth filter.
        """
        self.sampling_rate = sampling_rate
        self.filter_order = filter_order

    def bandpass_filter(
        self,
        ecg: np.ndarray,
        low_freq: float = 0.5,
        high_freq: float = 15.0
    ) -> np.ndarray:
        """Apply a bandpass Butterworth filter to ECG signal.

        Args:
            ecg: 1D array of ECG signal samples.
            low_freq: Lower cutoff frequency in Hz.
            high_freq: Upper cutoff frequency in Hz.

        Returns:
            Filtered ECG signal.
        """
        nyquist = self.sampling_rate / 2
        low = low_freq / nyquist
        high = high_freq / nyquist

        # Design Butterworth bandpass filter
        b, a = signal.butter(
            self.filter_order,
            [low, high],
            btype='band'
        )

        # Apply zero-phase filtering
        filtered = signal.filtfilt(b, a, ecg)

        return filtered

    def remove_baseline_wander(
        self,
        ecg: np.ndarray,
        cutoff: float = 0.5
    ) -> np.ndarray:
        """Remove baseline wander using a low-pass filter.

        Args:
            ecg: 1D array of ECG signal samples.
            cutoff: Cutoff frequency for baseline removal.

        Returns:
            ECG signal with baseline wander removed.
        """
        nyquist = self.sampling_rate / 2
        normalized_cutoff = cutoff / nyquist

        # Design low-pass filter
        b, a = signal.butter(3, normalized_cutoff, btype='low')

        # Subtract baseline estimate
        baseline = signal.filtfilt(b, a, ecg)

        return ecg - baseline

    def normalize_amplitude(
        self,
        ecg: np.ndarray,
        method: str = 'z-score'
    ) -> np.ndarray:
        """Normalize the amplitude of an ECG signal.

        Args:
            ecg: 1D array of ECG signal samples.
            method: Normalization method ('z-score' or 'min-max').

        Returns:
            Normalized ECG signal.
        """
        if method == 'z-score':
            mean = np.mean(ecg)
            std = np.std(ecg)
            if std < 1e-10:
                return np.zeros_like(ecg)
            return (ecg - mean) / std
        elif method == 'min-max':
            min_val = np.min(ecg)
            max_val = np.max(ecg)
            if max_val - min_val < 1e-10:
                return np.zeros_like(ecg)
            return (ecg - min_val) / (max_val - min_val)
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def preprocess_signal(
        self,
        ecg: np.ndarray,
        apply_baseline_removal: bool = True,
        apply_bandpass: bool = True
    ) -> np.ndarray:
        """Apply full preprocessing pipeline to an ECG signal.

        Args:
            ecg: 1D array of ECG signal samples.
            apply_baseline_removal: Whether to remove baseline wander.
            apply_bandpass: Whether to apply bandpass filter.

        Returns:
            Preprocessed ECG signal.
        """
        result = ecg.copy()

        if apply_baseline_removal:
            result = self.remove_baseline_wander(result)

        if apply_bandpass:
            result = self.bandpass_filter(result)

        return result

    def normalize_signal(self, ecg: np.ndarray, method: str = 'z-score') -> np.ndarray:
        """Normalize a signal using the specified method.

        Args:
            ecg: 1D array of ECG signal samples.
            method: Normalization method ('z-score' or 'min-max').

        Returns:
            Normalized ECG signal.
        """
        return self.normalize_amplitude(ecg, method=method)