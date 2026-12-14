"""Training pipeline for ECG classification model."""


from typing import Dict, Any, Optional, Tuple, Callable
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd


class ECGTrainer:
    """Trainer class for ECG classification model.

    Handles model training with callbacks, logging, and checkpointing.

    Attributes:
        model: The Keras model to train.
        class_weights: Optional class weights for imbalanced data.
        output_dir: Directory for saving outputs.
    """

    def __init__(
        self,
        model: keras.Model,
        class_weights: Optional[Dict[int, float]] = None,
        output_dir: str = "outputs"
    ):
        """Initialize the trainer.

        Args:
            model: Compiled Keras model.
            class_weights: Optional dict of class weights.
            output_dir: Directory for outputs.
        """
        self.model = model
        self.class_weights = class_weights
        self.output_dir = output_dir
        self.history = None

    def get_callbacks(
        self,
        monitor: str = 'val_loss',
        patience: int = 10,
        mode: str = 'min'
    ) -> list:
        """Create training callbacks.

        Args:
            monitor: Metric to monitor.
            patience: Early stopping patience.
            mode: 'min' or 'max' for monitoring metric.

        Returns:
            List of Keras callbacks.
        """
        callbacks = []

        # Early stopping
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor=monitor,
                patience=patience,
                mode=mode,
                restore_best_weights=True,
                verbose=1
            )
        )

        # Model checkpoint
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=f'{self.output_dir}/best_model.h5',
                monitor=monitor,
                save_best_only=True,
                mode=mode,
                verbose=1
            )
        )

        # Reduce learning rate on plateau
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        )

        return callbacks

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        class_weight_dict: Optional[Dict[str, float]] = None,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """Train the model.

        Args:
            X_train: Training features.
            y_train: Training labels.
            X_val: Validation features.
            y_val: Validation labels.
            epochs: Maximum number of epochs.
            batch_size: Batch size.
            class_weight_dict: Class weights for training.
            verbose: Verbosity level.

        Returns:
            Training history.
        """
        # Prepare class weights if provided
        fit_kwargs = {
            'x': X_train,
            'y': y_train,
            'validation_data': (X_val, y_val),
            'epochs': epochs,
            'batch_size': batch_size,
            'callbacks': self.get_callbacks(),
            'verbose': verbose
        }

        # Convert class weights if provided
        if class_weight_dict or self.class_weights:
            weights = class_weight_dict or self.class_weights
            # Convert string keys to int if needed
            if isinstance(list(weights.keys())[0], str):
                weights = {int(k): v for k, v in weights.items()}
            fit_kwargs['class_weight'] = weights

        # Train
        self.history = self.model.fit(**fit_kwargs)

        return self.history

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        return_predictions: bool = False
    ) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
        """Evaluate the model on test data.

        Args:
            X_test: Test features.
            y_test: Test labels.
            return_predictions: Whether to return predictions.

        Returns:
            Tuple of (metrics dict, predictions or None).
        """
        # Get predictions
        predictions = self.model.predict(X_test)
        y_pred = np.argmax(predictions, axis=1)

        # Compute metrics
        metrics = {}

        # Accuracy
        metrics['accuracy'] = np.mean(y_pred == y_test)

        # Per-class metrics
        for i in range(self.model.output_shape[-1]):
            mask_true = y_test == i
            mask_pred = y_pred == i

            if np.sum(mask_true) > 0:
                recall = np.sum(mask_pred & mask_true) / np.sum(mask_true)
            else:
                recall = 0.0

            if np.sum(mask_pred) > 0:
                precision = np.sum(mask_pred & mask_true) / np.sum(mask_pred)
            else:
                precision = 0.0

            metrics[f'class_{i}_recall'] = recall
            metrics[f'class_{i}_precision'] = precision

        # Macro-F1
        f1_scores = []
        for i in range(self.model.output_shape[-1]):
            mask_true = y_test == i
            mask_pred = y_pred == i

            tp = np.sum(mask_pred & mask_true)
            fp = np.sum(mask_pred & ~mask_true)
            fn = np.sum(mask_true & ~mask_pred)

            if 2*tp + fp + fn > 0:
                f1 = 2 * tp / (2*tp + fp + fn)
            else:
                f1 = 0.0
            f1_scores.append(f1)

        metrics['macro_f1'] = np.mean(f1_scores)

        if return_predictions:
            return metrics, predictions
        return metrics, None

    def load_weights(self, filepath: str) -> None:
        """Load model weights from file.

        Args:
            filepath: Path to weights file.
        """
        self.model.load_weights(filepath)

    def save_history(self, filepath: str) -> None:
        """Save training history to JSON.

        Args:
            filepath: Path to save history.
        """
        import json
        import os

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(self.history.history, f, indent=2)