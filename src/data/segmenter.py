"""Heartbeat extraction and segmentation from ECG signals."""


from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class Heartbeat:
    """Represents a single heartbeat segment.

    Attributes:
        signal: The heartbeat signal array.
        label: AAMI class label ('N', 'S', 'V', 'F', 'Q').
        patient_id: Patient/ recording ID.
        record_name: Name of the source record.
        annotation_index: Index in the original annotation.
        annotation_symbol: Original annotation symbol.
    """
    signal: np.ndarray
    label: str
    patient_id: int
    record_name: str
    annotation_index: int
    annotation_symbol: str


class HeartbeatSegmenter:
    """Segments ECG signals into individual heartbeats.

    This class extracts beats using R-wave peak detection and
    associates each beat with its annotation-based class label.

    Attributes:
        pre_window: Number of samples before the R-wave.
        post_window: Number of samples after the R-wave.
        sampling_rate: Sampling rate of the ECG signals.
    """

    def __init__(
        self,
        pre_window: int = 150,  # 0.4s at 360 Hz
        post_window: int = 150,  # 0.4s at 360 Hz
        sampling_rate: int = 360
    ):
        """Initialize the segmenter.

        Args:
            pre_window: Number of samples before R-wave for segmentation.
            post_window: Number of samples after R-wave for segmentation.
            sampling_rate: Sampling rate in Hz.
        """
        self.pre_window = pre_window
        self.post_window = post_window
        self.sampling_rate = sampling_rate

    def segment_heartbeats(
        self,
        ecg: np.ndarray,
        annotations: Any,  # wfdb.Annotation
        record_name: str,
        patient_id: int,
        aami_mapper: callable,
        min_label: str = 'N',
        max_label: str = 'V'
    ) -> List[Heartbeat]:
        """Extract heartbeats from an ECG signal.

        Args:
            ecg: 1D array of ECG signal samples.
            annotations: WFDB annotation record.
            record_name: Name of the source record.
            patient_id: Patient ID.
            aami_mapper: Function to map annotation symbols to AAMI classes.
            min_label: Minimum histogram bin label.
            max_label: Maximum histogram bin label.

        Returns:
            List of Heartbeat objects.
        """
        heartbeats = []
        sample_points = annotations.sample
        symbols = annotations.symbol

        for idx, (sample, symbol) in enumerate(zip(sample_points, symbols)):
            # Map to AAMI class
            aami_class = aami_mapper(symbol)

            if aami_class is None:
                continue

            # Calculate segment boundaries
            start = sample - self.pre_window
            end = sample + self.post_window + 1

            # Ensure boundaries are within signal
            if start < 0 or end > len(ecg):
                continue

            # Extract beat segment
            beat_signal = ecg[start:end].copy()

            # Create Heartbeat object
            heartbeat = Heartbeat(
                signal=beat_signal,
                label=aami_class,
                patient_id=patient_id,
                record_name=record_name,
                annotation_index=idx,
                annotation_symbol=symbol
            )

            heartbeats.append(heartbeat)

        return heartbeats

    def segment_all_records(
        self,
        records_data: Dict[str, Any],
        aami_mapper: callable
    ) -> pd.DataFrame:
        """Segment all records into a DataFrame.

        Args:
            records_data: Dictionary with keys 'signals', 'annotations',
                         'patient_ids', 'record_names' from MITBIHLoader.
            aami_mapper: Function to map annotation symbols to AAMI classes.

        Returns:
            DataFrame with columns: ['signal', 'label', 'patient_id',
                                    'record_name', 'annotation_index',
                                    'annotation_symbol']
        """
        all_heartbeats = []

        for sig, ann, pid, rname in zip(
            records_data['signals'],
            records_data['annotations'],
            records_data['patient_ids'],
            records_data['record_names']
        ):
            # Extract raw signal (first lead, assuming MLII)
            ecg = sig.p_signal[:, 0] if sig.p_signal.ndim > 1 else sig.p_signal

            heartbeats = self.segment_heartbeats(
                ecg=ecg,
                annotations=ann,
                record_name=rname,
                patient_id=pid,
                aami_mapper=aami_mapper
            )

            all_heartbeats.extend(heartbeats)

        # Convert to DataFrame
        data = {
            'signal': [h.signal for h in all_heartbeats],
            'label': [h.label for h in all_heartbeats],
            'patient_id': [h.patient_id for h in all_heartbeats],
            'record_name': [h.record_name for h in all_heartbeats],
            'annotation_index': [h.annotation_index for h in all_heartbeats],
            'annotation_symbol': [h.annotation_symbol for h in all_heartbeats],
        }

        return pd.DataFrame(data)

    def get_waveform_bounds(self, annotation_sample: int) -> Tuple[int, int]:
        """Calculate the sample bounds for a heartbeat segment.

        Args:
            annotation_sample: The sample index of the annotation.

        Returns:
            Tuple of (start_sample, end_sample).
        """
        start = annotation_sample - self.pre_window
        end = annotation_sample + self.post_window + 1
        return start, end


def create_heartbeat_dataset(
    loader: Any,  # MITBIHLoader instance
    segmenter: HeartbeatSegmenter,
    preprocessor: Any,  # ECGPreprocessor instance
    record_names: Optional[List[str]] = None
) -> pd.DataFrame:
    """Create a dataset of heartbeats from raw records.

    This is a convenience function that combines loading, preprocessing,
    and segmentation.

    Args:
        loader: MITBIHLoader instance.
        segmenter: HeartbeatSegmenter instance.
        preprocessor: ECGPreprocessor instance.
        record_names: Optional list of specific records to process.

    Returns:
        DataFrame of preprocessed heartbeats.
    """
    # Load all records
    records_data = loader.load_all_records(record_names)

    # Create mapper function
    def map_symbol(symbol):
        return loader.map_to_aami_class(symbol)

    # Segment heartbeats
    df = segmenter.segment_all_records(records_data, map_symbol)

    # Preprocess signals
    def preprocess_signal(sig):
        return preprocessor.preprocess_signal(sig)

    df['signal'] = df['signal'].apply(preprocess_signal)

    return df