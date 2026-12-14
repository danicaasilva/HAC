"""Data loader for MIT-BIH Arrhythmia Database."""


import os
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
import wfdb


class MITBIHLoader:
    """Loader for the MIT-BIH Arrhythmia Database.

    This class handles downloading, loading, and extracting annotations
    from the MIT-BIH Arrhythmia Database.

    Attributes:
        data_dir: Directory where the database records are stored.
    """

    # AAMI five-class mapping
    AAMI_CLASSES = {
        'N': 'N',  # Normal beats
        'L': 'N',  # Left bundle branch block beats -> N
        'R': 'N',  # Right bundle branch block beats -> N
        'B': 'N',  # Bifurcated bundle branch block beats -> N
        'A': 'S',  # Premature atrial contractions -> S
        'a': 'S',  # Premature atrial contractions (a) -> S
        'J': 'S',  # Junctional premature beats -> S
        'S': 'S',  # Premature supraventricular beats -> S
        'e': 'S',  # Atrial escape beats -> S
        'f': 'S',  # Junctional escape beats -> S
        'Q': 'Q',  # Unclassifiable beats -> Q (rare)
        '?': 'Q',  # Unknown beat type -> Q
        'V': 'V',  # Premature ventricular contractions -> V
        '/': 'Q',  # PVCs without proper morphology -> Q
        'F': 'F',  # Fusion beats -> F
        'x': 'Q',  # Low voltage QRS -> Q
    }

    def __init__(self, data_dir: str = "data/raw/mit-bih"):
        """Initialize the loader.

        Args:
            data_dir: Path to the directory containing MIT-BIH records.
        """
        self.data_dir = data_dir

    def list_available_records(self) -> List[str]:
        """List all available record names in the data directory.

        Returns:
            List of record names (without extension).
        """
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(
                f"Data directory {self.data_dir} does not exist. "
                "Please download the MIT-BIH database first."
            )

        records = []
        for f in os.listdir(self.data_dir):
            if f.endswith('.dat') or f.endswith('.hea'):
                # Remove extension to get record name
                name = os.path.splitext(f)[0]
                if name not in records:
                    records.append(name)

        return sorted(records)

    def load_record(self, record_name: str) -> Tuple[wfdb.Record, wfdb.Record]:
        """Load a single record and its annotation.

        Args:
            record_name: Name of the record to load (without extension).

        Returns:
            Tuple of (signal record, annotation record).
        """
        record_path = os.path.join(self.data_dir, record_name)

        # Load the signal record
        sig = wfdb.rdrecord(record_path, physical=True)

        # Load the annotation record
        ann = wfdb.rdann(record_path, 'atr')

        return sig, ann

    def get_patient_id(self, record_name: str) -> int:
        """Extract patient ID from record name.

        MIT-BIH recording numbers correspond to patients.

        Args:
            record_name: Name of the record (e.g., '100', '234').

        Returns:
            Patient ID as integer.
        """
        return int(record_name)

    def is_valid_annotation(self, annotation_symbol: str) -> bool:
        """Check if an annotation symbol should be classified.

        Args:
            annotation_symbol: The annotation symbol from WFDB.

        Returns:
            True if the symbol maps to a valid AAMI class, False otherwise.
        """
        return annotation_symbol in self.AAMI_CLASSES

    def map_to_aami_class(self, annotation_symbol: str) -> Optional[str]:
        """Map an annotation symbol to an AAMI class.

        Args:
            annotation_symbol: The annotation symbol from WFDB.

        Returns:
            AAMI class label ('N', 'S', 'V', 'F', 'Q') or None if not classifiable.
        """
        return self.AAMI_CLASSES.get(annotation_symbol)

    def load_all_records(self, record_names: Optional[List[str]] = None) -> dict:
        """Load multiple records and combine their data.

        Args:
            record_names: List of record names to load. If None, loads all available.

        Returns:
            Dictionary with keys: 'signals', 'annotations', 'patient_ids', 'record_names'
        """
        if record_names is None:
            record_names = self.list_available_records()

        all_data = {
            'signals': [],
            'annotations': [],
            'patient_ids': [],
            'record_names': [],
        }

        for name in record_names:
            sig, ann = self.load_record(name)

            patient_id = self.get_patient_id(name)

            all_data['signals'].append(sig)
            all_data['annotations'].append(ann)
            all_data['patient_ids'].append(patient_id)
            all_data['record_names'].append(name)

        return all_data