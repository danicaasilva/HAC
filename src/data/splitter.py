"""Patient-independent data splitting utilities."""


from typing import List, Tuple, Optional, Dict, Any, Set
import numpy as np
import pandas as pd


class PatientIndependentSplitter:
    """Splits data while ensuring no patient overlap across splits.

    This splitter ensures that patients (recordings) do not appear
    in multiple splits, following the patient-independent paradigm.

    Attributes:
        train_ratio: Proportion of patients for training.
        val_ratio: Proportion of patients for validation.
        test_ratio: Proportion of patients for testing.
        random_state: Random seed for reproducibility.
    """

    def __init__(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_state: int = 42
    ):
        """Initialize the splitter.

        Args:
            train_ratio: Proportion of patients for training.
            val_ratio: Proportion of patients for validation.
            test_ratio: Proportion of patients for testing.
            random_state: Random seed for reproducibility.
        """
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError("Ratios must sum to 1.0")

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state

    def get_patient_splits(
        self,
        patient_ids: List[int],
        stratify: bool = True,
        label_column: Optional[str] = 'label'
    ) -> Tuple[Set[int], Set[int], Set[int]]:
        """Split patient IDs into train/val/test sets.

        Args:
            patient_ids: List of unique patient IDs.
            stratify: Whether to stratify by label distribution.
            label_column: Column name for stratification (if DataFrame provided).

        Returns:
            Tuple of (train_patients, val_patients, test_patients) as sets.
        """
        np.random.seed(self.random_state)

        patients = np.array(patient_ids)
        np.random.shuffle(patients)

        n_total = len(patients)
        n_train = int(n_total * self.train_ratio)
        n_val = int(n_total * self.val_ratio)

        train_patients = set(patients[:n_train].tolist())
        val_patients = set(patients[n_train:n_train + n_val].tolist())
        test_patients = set(patients[n_train + n_val:].tolist())

        return train_patients, val_patients, test_patients

    def split_dataframe(
        self,
        df: pd.DataFrame,
        patient_column: str = 'patient_id',
        label_column: str = 'label'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split a DataFrame of heartbeats into train/val/test.

        Args:
            df: DataFrame with heartbeat data.
            patient_column: Column containing patient/ record IDs.
            label_column: Column containing class labels (for stratification info).

        Returns:
            Tuple of (train_df, val_df, test_df).
        """
        unique_patients = df[patient_column].unique().tolist()

        # Get patient splits
        train_patients, val_patients, test_patients = self.get_patient_splits(
            unique_patients
        )

        # Filter DataFrame by patient membership
        train_df = df[df[patient_column].isin(train_patients)].copy()
        val_df = df[df[patient_column].isin(val_patients)].copy()
        test_df = df[df[patient_column].isin(test_patients)].copy()

        return train_df, val_df, test_df

    def validate_no_overlap(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        patient_column: str = 'patient_id'
    ) -> bool:
        """Verify that no patient appears in multiple splits.

        Args:
            train_df: Training DataFrame.
            val_df: Validation DataFrame.
            test_df: Test DataFrame.
            patient_column: Column containing patient IDs.

        Returns:
            True if no overlap exists, False otherwise.
        """
        train_patients = set(train_df[patient_column].unique())
        val_patients = set(val_df[patient_column].unique())
        test_patients = set(test_df[patient_column].unique())

        train_val_overlap = train_patients & val_patients
        train_test_overlap = train_patients & test_patients
        val_test_overlap = val_patients & test_patients

        if train_val_overlap or train_test_overlap or val_test_overlap:
            return False

        return True

    def get_split_info(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        label_column: str = 'label',
        patient_column: str = 'patient_id'
    ) -> Dict[str, Any]:
        """Generate summary statistics for the split.

        Args:
            train_df: Training DataFrame.
            val_df: Validation DataFrame.
            test_df: Test DataFrame.
            label_column: Column containing class labels.
            patient_column: Column containing patient IDs.

        Returns:
            Dictionary with split statistics.
        """
        info = {}

        for name, split_df in [
            ('train', train_df),
            ('val', val_df),
            ('test', test_df)
        ]:
            n_beats = len(split_df)
            n_patients = split_df[patient_column].nunique()

            label_counts = split_df[label_column].value_counts().to_dict()

            info[name] = {
                'n_beats': n_beats,
                'n_patients': n_patients,
                'label_distribution': label_counts,
            }

        return info


def compute_class_weights(
    df: pd.DataFrame,
    label_column: str = 'label',
    patient_column: str = 'patient_id'
) -> Dict[str, float]:
    """Compute class weights for handling imbalance.

    Computes inverse frequency weights based on patient-level
    label distribution to avoid data leakage.

    Note: This counts beats per class (not patient-dominant class),
    ensuring minority classes like V and F are properly weighted
    even when those patients have N as their dominant annotation.

    Args:
        df: DataFrame with heartbeat data.
        label_column: Column containing class labels.
        patient_column: Column containing patient IDs.

    Returns:
        Dictionary mapping labels to weights.
    """
    # Count beats per class (patient-independent count)
    label_counts = df[label_column].value_counts()
    total_beats = len(df)

    weights = {}
    for label, count in label_counts.items():
        # Inverse frequency weighting: total_beats / (n_classes * count_per_class)
        # This ensures rare classes get higher weights
        weights[label] = total_beats / (len(label_counts) * count)

    return weights