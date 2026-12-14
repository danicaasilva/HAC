"""Evaluation metrics and visualization utilities."""


from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt

# Seaborn is optional
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    sns = None


class ECGEvaluator:
    """Evaluator for ECG classification models.

    Computes comprehensive metrics and generates visualizations.

    Attributes:
        class_names: List of class labels.
    """

    def __init__(self, class_names: Optional[List[str]] = None):
        """Initialize the evaluator.

        Args:
            class_names: List of class names. Defaults to AAMI classes.
        """
        if class_names is None:
            class_names = ['N', 'S', 'V', 'F', 'Q']
        self.class_names = class_names

    def compute_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        normalize: str = 'true'
    ) -> np.ndarray:
        """Compute confusion matrix.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            normalize: Normalization mode ('true', 'pred', 'all', or None).

        Returns:
            Confusion matrix.
        """
        return confusion_matrix(y_true, y_pred, normalize=normalize)

    def compute_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """Compute detailed classification report.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.

        Returns:
            Dictionary with metrics.
        """
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        return report

    def compute_roc_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        average: str = 'macro'
    ) -> Dict[str, Any]:
        """Compute ROC-AUC metrics.

        Args:
            y_true: True labels.
            y_prob: Class probability predictions.
            average: Averaging method for multiclass.

        Returns:
            Dictionary with ROC metrics.
        """
        n_classes = len(self.class_names)

        # Compute one-vs-rest ROC for each class
        fpr_dict = {}
        tpr_dict = {}
        auc_dict = {}

        for i in range(n_classes):
            # Binarize y_true for class i
            y_true_binary = (y_true == i).astype(int)
            fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, i])
            auc_score = auc(fpr, tpr)

            fpr_dict[i] = fpr
            tpr_dict[i] = tpr
            auc_dict[i] = auc_score

        # Macro-average
        macro_auc = np.mean(list(auc_dict.values()))

        return {
            'fpr': fpr_dict,
            'tpr': tpr_dict,
            'auc_per_class': auc_dict,
            'macro_auc': macro_auc,
        }

    def compute_precision_recall_f1(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Compute precision, recall, and F1 scores.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.

        Returns:
            Dictionary with metrics per class and macro averages.
        """
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, zero_division=0
        )

        return {
            'precision_per_class': precision,
            'recall_per_class': recall,
            'f1_per_class': f1,
            'support': support,
            'macro_precision': np.mean(precision),
            'macro_recall': np.mean(recall),
            'macro_f1': np.mean(f1),
        }

    def get_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Compute all evaluation metrics.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_prob: Optional probability predictions for ROC-AUC.

        Returns:
            Dictionary with all metrics.
        """
        metrics = {}

        # Confusion matrix
        metrics['confusion_matrix'] = self.compute_confusion_matrix(y_true, y_pred)

        # Classification report
        metrics['classification_report'] = self.compute_classification_report(y_true, y_pred)

        # Precision/Recall/F1
        prf = self.compute_precision_recall_f1(y_true, y_pred)
        metrics['precision'] = prf['macro_precision']
        metrics['recall'] = prf['macro_recall']
        metrics['f1'] = prf['macro_f1']
        metrics['precision_per_class'] = prf['precision_per_class']
        metrics['recall_per_class'] = prf['recall_per_class']
        metrics['f1_per_class'] = prf['f1_per_class']

        # Accuracy
        metrics['accuracy'] = np.mean(y_pred == y_true)

        # ROC-AUC if probabilities provided
        if y_prob is not None:
            metrics['roc_auc'] = self.compute_roc_metrics(y_true, y_prob)

        return metrics


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    normalize: str = 'true',
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = 'Blues'
) -> plt.Figure:
    """Plot confusion matrix.

    Args:
        cm: Confusion matrix array.
        class_names: List of class labels.
        normalize: Normalization mode.
        figsize: Figure size.
        cmap: Colormap name.

    Returns:
        matplotlib Figure.
    """
    if not HAS_SEABORN:
        raise ImportError("seaborn is required for plot_confusion_matrix. Install with: pip install seaborn")

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix ({normalize} normalized)')

    plt.tight_layout()
    return fig


def plot_roc_curves(
    fpr_dict: Dict[int, np.ndarray],
    tpr_dict: Dict[int, np.ndarray],
    auc_dict: Dict[int, float],
    class_names: List[str],
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """Plot ROC curves for all classes.

    Args:
        fpr_dict: Dictionary of FPR arrays per class.
        tpr_dict: Dictionary of TPR arrays per class.
        auc_dict: Dictionary of AUC scores per class.
        class_names: List of class labels.
        figsize: Figure size.

    Returns:
        matplotlib Figure.
    """
    if not HAS_SEABORN:
        raise ImportError("seaborn is required for plot_roc_curves. Install with: pip install seaborn")

    fig, ax = plt.subplots(figsize=figsize)

    colors = sns.color_palette('tab10', n_colors=len(class_names))

    for i, (fpr, tpr, auc_score, name) in enumerate(
        zip(fpr_dict.values(), tpr_dict.values(), auc_dict.values(), class_names)
    ):
        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f'{name} (AUC = {auc_score:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves')
    ax.legend(loc='lower right')

    plt.tight_layout()
    return fig


def plot_macro_metrics(
    metrics_history: Dict[str, List[float]],
    metric_name: str = 'accuracy',
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """Plot training metrics over epochs.

    Args:
        metrics_history: Dictionary of metric histories from training.
        metric_name: Name of metric to plot.
        figsize: Figure size.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if metric_name in metrics_history:
        ax.plot(metrics_history[metric_name], label=metric_name.capitalize())

    if f'val_{metric_name}' in metrics_history:
        ax.plot(metrics_history[f'val_{metric_name}'], label=f'Val {metric_name.capitalize()}')

    ax.set_xlabel('Epoch')
    ax.set_ylabel(metric_name.capitalize())
    ax.set_title(f'{metric_name.capitalize()} over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig