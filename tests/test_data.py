"""Tests for data loading and preprocessing modules."""


import pytest
import numpy as np
import pandas as pd
from src.data.loader import MITBIHLoader
from src.data.processor import ECGPreprocessor
from src.data.segmenter import HeartbeatSegmenter, Heartbeat
from src.data.splitter import PatientIndependentSplitter


class TestMITBIHLoader:
    """Tests for MITBIHLoader class."""

    def test_loader_initialization(self, tmp_path):
        """Test loader can be initialized."""
        loader = MITBIHLoader(data_dir=str(tmp_path))
        assert loader.data_dir == str(tmp_path)

    def test_aami_mapping(self):
        """Test AAMI class mapping."""
        loader = MITBIHLoader()

        # Test valid mappings
        assert loader.map_to_aami_class('N') == 'N'
        assert loader.map_to_aami_class('L') == 'N'  # LBC -> N
        assert loader.map_to_aami_class('A') == 'S'  # PAC -> S
        assert loader.map_to_aami_class('V') == 'V'  # PVC -> V
        assert loader.map_to_aami_class('F') == 'F'  # Fusion -> F

    def test_invalid_annotation(self):
        """Test Q-class mapping for unclassifiable annotations."""
        loader = MITBIHLoader()

        # Per AAMI EC57, 'x' and '?' map to Q (Unclassifiable)
        assert loader.map_to_aami_class('x') == 'Q'
        assert loader.map_to_aami_class('?') == 'Q'
        # Truly unknown symbols should return None
        assert loader.map_to_aami_class('ZZZ') is None


class TestECGPreprocessor:
    """Tests for ECGPreprocessor class."""

    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = ECGPreprocessor(sampling_rate=360)
        assert preprocessor.sampling_rate == 360

    def test_amplitude_normalization_zscore(self):
        """Test z-score normalization."""
        preprocessor = ECGPreprocessor()

        # Create test signal
        np.random.seed(42)
        signal = np.random.randn(300) * 0.5 + 1.0

        normalized = preprocessor.normalize_amplitude(signal, method='z-score')

        assert np.abs(np.mean(normalized)) < 0.1
        assert np.abs(np.std(normalized) - 1.0) < 0.1

    def test_amplitude_normalization_minmax(self):
        """Test min-max normalization."""
        preprocessor = ECGPreprocessor()

        signal = np.linspace(0, 10, 300)

        normalized = preprocessor.normalize_amplitude(signal, method='min-max')

        assert np.abs(np.min(normalized)) < 1e-6
        assert np.abs(np.max(normalized) - 1.0) < 1e-6


class TestHeartbeatSegmenter:
    """Tests for HeartbeatSegmenter class."""

    def test_segmenter_initialization(self):
        """Test segmenter initialization."""
        segmenter = HeartbeatSegmenter()
        assert segmenter.pre_window == 150
        assert segmenter.post_window == 150

    def test_segment_heartbeats(self):
        """Test heartbeat segmentation."""
        segmenter = HeartbeatSegmenter(pre_window=50, post_window=50)

        # Create mock ECG and annotations
        ecg = np.random.randn(500)

        # Create mock annotation-like object
        class MockAnn:
            sample = np.array([250])
            symbol = ['N']

        ann = MockAnn()

        def mapper(symbol):
            return 'N' if symbol == 'N' else None

        heartbeats = segmenter.segment_heartbeats(
            ecg=ecg,
            annotations=ann,
            record_name='100',
            patient_id=100,
            aami_mapper=mapper
        )

        assert len(heartbeats) == 1
        assert heartbeats[0].label == 'N'
        assert heartbeats[0].patient_id == 100
        assert len(heartbeats[0].signal) == 101  # 50 + 50 + 1


class TestPatientIndependentSplitter:
    """Tests for PatientIndependentSplitter class."""

    def test_splitter_initialization(self):
        """Test splitter initialization."""
        splitter = PatientIndependentSplitter(
            train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
        )
        assert splitter.train_ratio == 0.7
        assert splitter.val_ratio == 0.15
        assert splitter.test_ratio == 0.15

    def test_invalid_ratios(self):
        """Test that invalid ratios raise error."""
        with pytest.raises(ValueError):
            PatientIndependentSplitter(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)

    def test_no_overlap_validation(self):
        """Test validation of no patient overlap."""
        # Create test data
        train_df = pd.DataFrame({
            'patient_id': [1, 2, 3],
            'signal': [np.zeros(300)] * 3
        })
        val_df = pd.DataFrame({
            'patient_id': [4, 5],
            'signal': [np.zeros(300)] * 2
        })
        test_df = pd.DataFrame({
            'patient_id': [6, 7],
            'signal': [np.zeros(300)] * 2
        })

        splitter = PatientIndependentSplitter()
        assert splitter.validate_no_overlap(train_df, val_df, test_df)

    def test_overlap_detection(self):
        """Test that overlapping patients are detected."""
        train_df = pd.DataFrame({
            'patient_id': [1, 2, 3],
            'signal': [np.zeros(300)] * 3
        })
        val_df = pd.DataFrame({
            'patient_id': [2, 3],  # Overlap with train!
            'signal': [np.zeros(300)] * 2
        })
        test_df = pd.DataFrame({
            'patient_id': [4, 5],
            'signal': [np.zeros(300)] * 2
        })

        splitter = PatientIndependentSplitter()
        assert not splitter.validate_no_overlap(train_df, val_df, test_df)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])