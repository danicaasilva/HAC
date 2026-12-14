"""End-to-end training pipeline."""


from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .trainer import ECGTrainer
from ..models.cnn import ECG1DCNN


class TrainingPipeline:
    """Complete training pipeline for ECG classification.

    Orchestrates data preparation, model creation, training, and evaluation.

    Attributes:
        label_encoder: Encoder for class labels.
        trainer: ECGTrainer instance.
    """

    AAMI_LABELS = ['N', 'S', 'V', 'F', 'Q']

    def __init__(
        self,
        input_shape: Tuple[int, int] = (300, 1),
        num_classes: int = 5,
        class_weights: Optional[Dict[int, float]] = None,
        output_dir: str = "outputs"
    ):
        """Initialize the training pipeline.

        Args:
            input_shape: Shape of input ECG segments.
            num_classes: Number of classes.
            class_weights: Optional class weights.
            output_dir: Directory for outputs.
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.class_weights = class_weights
        self.output_dir = output_dir

        self.label_encoder = None
        self.trainer = None
        self.model = None

    def prepare_labels(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        label_column: str = 'label'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare train/val/test arrays with encoded labels.

        Args:
            train_df: Training DataFrame.
            val_df: Validation DataFrame.
            test_df: Test DataFrame.
            label_column: Column containing labels.

        Returns:
            Tuple of (X_train, y_train, X_val, y_val, X_test, y_test).
        """
        # Fit label encoder on training labels
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(train_df[label_column].values)

        # Convert signals to numpy arrays
        X_train = np.stack(train_df['signal'].values)
        X_val = np.stack(val_df['signal'].values)
        X_test = np.stack(test_df['signal'].values)

        # Reshape for CNN input (add channel dimension)
        X_train = X_train.reshape(X_train.shape[0], -1, 1)
        X_val = X_val.reshape(X_val.shape[0], -1, 1)
        X_test = X_test.reshape(X_test.shape[0], -1, 1)

        # Encode labels
        y_train = self.label_encoder.transform(train_df[label_column].values)
        y_val = self.label_encoder.transform(val_df[label_column].values)
        y_test = self.label_encoder.transform(test_df[label_column].values)

        return X_train, y_train, X_val, y_val, X_test, y_test

    def build_model(self) -> None:
        """Build and compile the model."""
        cnn = ECG1DCNN(
            input_shape=self.input_shape,
            num_classes=self.num_classes
        )
        self.model = cnn.compile_model(learning_rate=0.001)

    def run(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        label_column: str = 'label',
        epochs: int = 100,
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """Run the complete training pipeline.

        Args:
            train_df: Training DataFrame.
            val_df: Validation DataFrame.
            test_df: Test DataFrame.
            label_column: Column containing labels.
            epochs: Maximum training epochs.
            batch_size: Batch size.

        Returns:
            Dictionary with training results.
        """
        # Prepare data
        X_train, y_train, X_val, y_val, X_test, y_test = self.prepare_labels(
            train_df, val_df, test_df, label_column
        )

        # Build model if needed
        if self.model is None:
            self.build_model()

        # Create trainer
        self.trainer = ECGTrainer(
            model=self.model,
            class_weights=self.class_weights,
            output_dir=self.output_dir
        )

        # Train
        print("Starting training...")
        history = self.trainer.train(
            X_train, y_train,
            X_val, y_val,
            epochs=epochs,
            batch_size=batch_size
        )

        # Evaluate
        print("\nEvaluating on test set...")
        metrics, predictions = self.trainer.evaluate(
            X_test, y_test,
            return_predictions=True
        )

        # Generate predictions
        y_pred = np.argmax(predictions, axis=1)
        y_pred_labels = self.label_encoder.inverse_transform(y_pred)

        # Results
        results = {
            'history': history.history,
            'test_metrics': metrics,
            'y_test': y_test,
            'y_test_labels': test_df[label_column].values,
            'y_pred': y_pred,
            'y_pred_labels': y_pred_labels,
            'predictions': predictions,
        }

        return results

    def get_mapping(self) -> Dict[str, int]:
        """Get label to index mapping."""
        return {label: idx for idx, label in enumerate(self.label_encoder.classes_)}