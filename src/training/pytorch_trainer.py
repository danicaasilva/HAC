"""PyTorch training utilities for ECG classification."""


from typing import Dict, Any, Optional, Tuple, Callable, List
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

# TensorBoard is optional - try to import but handle gracefully
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    SummaryWriter = None


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, reduction: str = 'mean'):
        """Initialize Focal Loss.

        Args:
            alpha: Class weights tensor of shape (num_classes,). If None, no class weighting.
            gamma: Focusing parameter (default: 2.0). Higher gamma reduces loss for well-classified examples.
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs: Logits of shape (batch_size, num_classes).
            targets: Class indices of shape (batch_size,).

        Returns:
            Scalar loss (or per-sample if reduction='none').
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class PyTorchTrainer:
    """Trainer class for PyTorch ECG classification model.

    Handles model training with callbacks, logging, and checkpointing.

    Attributes:
        model: The PyTorch model to train.
        device: Device to train on (cuda/cpu).
        output_dir: Directory for saving outputs.
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[str] = None,
        output_dir: str = "outputs",
        log_interval: int = 10
    ):
        """Initialize the trainer.

        Args:
            model: PyTorch model.
            device: Device for training. Auto-detected if None.
            output_dir: Directory for outputs.
            log_interval: Steps between logging.
        """
        self.model = model
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.output_dir = output_dir
        self.log_interval = log_interval
        self.writer = None

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f'{output_dir}/figures', exist_ok=True)

    def get_optimizer(
        self,
        lr: float = 0.001,
        weight_decay: float = 1e-4,
        optimizer_type: str = 'adamw'
    ) -> torch.optim.Optimizer:
        """Create optimizer.

        Args:
            lr: Learning rate.
            weight_decay: L2 regularization.
            optimizer_type: 'adam', 'adamw', or 'sgd'.

        Returns:
            PyTorch optimizer.
        """
        if optimizer_type == 'adam':
            return torch.optim.Adam(self.model.parameters(), lr=lr)
        elif optimizer_type == 'adamw':
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'sgd':
            return torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

    def get_criterion(
        self,
        class_weights: Optional[List[float]] = None,
        focal_gamma: float = 2.0,
        use_focal: bool = True
    ) -> nn.Module:
        """Create loss function.

        Args:
            class_weights: Optional class weights (used as alpha for FocalLoss).
            focal_gamma: Focal loss gamma (focusing parameter).
            use_focal: Whether to use FocalLoss (True) or standard CrossEntropyLoss (False).

        Returns:
            Loss function.
        """
        if class_weights:
            weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
        else:
            weights = None

        if use_focal:
            return FocalLoss(alpha=weights, gamma=focal_gamma)
        else:
            if weights is not None:
                return nn.CrossEntropyLoss(weight=weights)
            return nn.CrossEntropyLoss()

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 0.001,
        class_weights: Optional[List[float]] = None,
        early_stopping_patience: int = 10,
        weight_decay: float = 1e-3,
        focal_gamma: float = 2.0,
        use_focal: bool = True,
        use_weighted_sampler: bool = True,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """Train the model.

        Args:
            X_train: Training features.
            y_train: Training labels.
            X_val: Validation features.
            y_val: Validation labels.
            epochs: Number of epochs.
            batch_size: Batch size.
            lr: Learning rate.
            class_weights: Class weights for training.
            early_stopping_patience: Patience for early stopping.
            weight_decay: L2 regularization strength.
            focal_gamma: Focal loss gamma (focusing parameter).
            use_focal: Whether to use FocalLoss.
            use_weighted_sampler: Whether to use WeightedRandomSampler for training.
            verbose: Print progress.

        Returns:
            Training history.
        """
        # Create data loaders
        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )
        val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long)
        )

        # Use WeightedRandomSampler for imbalanced data
        if use_weighted_sampler and class_weights:
            # Compute per-sample weights based on class weights
            sample_weights = [class_weights[label] for label in y_train]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        else:
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Setup optimizer and criterion
        optimizer = self.get_optimizer(lr=lr, weight_decay=weight_decay)
        criterion = self.get_criterion(class_weights=class_weights, focal_gamma=focal_gamma, use_focal=use_focal)

        # Training history
        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        best_val_loss = float('inf')
        patience_counter = 0

        # Setup TensorBoard (optional)
        self.writer = None
        if HAS_TENSORBOARD:
            self.writer = SummaryWriter(os.path.join(self.output_dir, 'runs'))

        # Training loop
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_x, batch_y in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', disable=not verbose):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += batch_y.size(0)
                train_correct += predicted.eq(batch_y).sum().item()

            # Calculate metrics
            train_loss /= len(train_loader)
            train_acc = train_correct / train_total

            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += batch_y.size(0)
                    val_correct += predicted.eq(batch_y).sum().item()

            val_loss /= len(val_loader)
            val_acc = val_correct / val_total

            # Update history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)

            # Log to TensorBoard (if available)
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)

            # Print progress
            if verbose:
                print(f'Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, '
                      f'Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}')

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), f'{self.output_dir}/best_model.pt')
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f'Early stopping at epoch {epoch+1}')
                    break

        if self.writer:
            self.writer.close()
        return history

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
        test_dataset = TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long)
        )
        test_loader = DataLoader(test_dataset, batch_size=32)

        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)
                predictions = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(predictions)
                all_labels.extend(batch_y.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        # Compute metrics
        accuracy = np.mean(all_preds == all_labels)

        # Per-class metrics
        metrics = {'accuracy': accuracy}
        n_classes = self.model.num_classes

        precision_per_class = []
        recall_per_class = []
        f1_per_class = []

        for i in range(n_classes):
            tp = np.sum((all_preds == i) & (all_labels == i))
            fp = np.sum((all_preds == i) & (all_labels != i))
            fn = np.sum((all_preds != i) & (all_labels == i))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            precision_per_class.append(precision)
            recall_per_class.append(recall)
            f1_per_class.append(f1)

        metrics['precision'] = np.mean(precision_per_class)
        metrics['recall'] = np.mean(recall_per_class)
        metrics['f1'] = np.mean(f1_per_class)
        metrics['precision_per_class'] = precision_per_class
        metrics['recall_per_class'] = recall_per_class
        metrics['f1_per_class'] = f1_per_class

        if return_predictions:
            return metrics, all_preds
        return metrics, None

    def load_weights(self, filepath: str) -> None:
        """Load model weights from file."""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))