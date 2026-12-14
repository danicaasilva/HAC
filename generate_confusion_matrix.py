#!/usr/bin/env python3
"""Generate confusion matrix from saved predictions."""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Try seaborn, fall back to matplotlib
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("Seaborn not available, using matplotlib only")

from src.data.loader import MITBIHLoader
from src.data.processor import ECGPreprocessor
from src.data.segmenter import HeartbeatSegmenter
from src.data.splitter import PatientIndependentSplitter
from src.models.pytorch_cnn import ECG1DCNN
from src.training.pytorch_trainer import PyTorchTrainer


def plot_confusion_matrix_matplotlib(cm, class_names, normalize='true', figsize=(10, 8), cmap='Blues'):
    """Plot confusion matrix using only matplotlib."""
    fig, ax = plt.subplots(figsize=figsize)

    # Normalize if requested
    if normalize == 'true':
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)
        display_cm = cm_norm
        fmt = '.2f'
    elif normalize == 'pred':
        cm_norm = cm.astype('float') / cm.sum(axis=0)[np.newaxis, :]
        cm_norm = np.nan_to_num(cm_norm)
        display_cm = cm_norm
        fmt = '.2f'
    elif normalize == 'all':
        display_cm = cm.astype('float') / cm.sum()
        fmt = '.2f'
    else:
        display_cm = cm
        fmt = 'd'

    # Plot
    im = ax.imshow(display_cm, interpolation='nearest', cmap=cmap, aspect='auto', vmin=0, vmax=1 if normalize else None)
    ax.figure.colorbar(im, ax=ax)

    # Ticks
    ax.set(xticks=np.arange(len(class_names)),
           yticks=np.arange(len(class_names)),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='True label',
           xlabel='Predicted label',
           title=f'Confusion Matrix ({normalize} normalized)' if normalize else 'Confusion Matrix (counts)')

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate
    thresh = display_cm.max() / 2.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(display_cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if display_cm[i, j] > thresh else "black",
                    fontsize=12)

    # Add counts as secondary annotation
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if normalize:
                ax.text(j, i + 0.3, f'({cm[i, j]:d})',
                        ha="center", va="center",
                        color="gray" if display_cm[i, j] > thresh else "dimgray",
                        fontsize=9)

    plt.tight_layout()
    return fig


def main():
    # Load predictions
    pred_df = pd.read_csv('outputs/predictions.csv')
    y_true_str = pred_df['y_true'].values
    y_pred_str = pred_df['y_pred'].values

    label_map = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4}
    inv_label_map = {v: k for k, v in label_map.items()}
    class_names = ['N', 'S', 'V', 'F', 'Q']

    y_true = np.array([label_map[l] for l in y_true_str])
    y_pred = np.array([label_map[l] for l in y_pred_str])

    # Compute confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)

    print("Confusion Matrix (counts):")
    print(cm)
    print()
    print("Row sums (support):", cm.sum(axis=1))
    print("Col sums (predicted):", cm.sum(axis=0))

    # Save raw matrix
    np.save('outputs/figures/confusion_matrix_counts.npy', cm)

    # Generate normalized versions
    cm_true = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_true = np.nan_to_num(cm_true)
    np.save('outputs/figures/confusion_matrix_normalized_true.npy', cm_true)

    cm_pred = cm.astype('float') / cm.sum(axis=0)[np.newaxis, :]
    cm_pred = np.nan_to_num(cm_pred)
    np.save('outputs/figures/confusion_matrix_normalized_pred.npy', cm_pred)

    # Plot: counts
    fig = plot_confusion_matrix_matplotlib(cm, class_names, normalize=None, figsize=(10, 8))
    fig.savefig('outputs/figures/confusion_matrix_counts.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: outputs/figures/confusion_matrix_counts.png")

    # Plot: true normalized (recall view)
    fig = plot_confusion_matrix_matplotlib(cm, class_names, normalize='true', figsize=(10, 8))
    fig.savefig('outputs/figures/confusion_matrix_normalized_true.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: outputs/figures/confusion_matrix_normalized_true.png")

    # Plot: pred normalized (precision view)
    fig = plot_confusion_matrix_matplotlib(cm, class_names, normalize='pred', figsize=(10, 8))
    fig.savefig('outputs/figures/confusion_matrix_normalized_pred.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("Saved: outputs/figures/confusion_matrix_normalized_pred.png")

    # Also generate using seaborn if available (prettier)
    if HAS_SEABORN:
        import seaborn as sns
        for name, cm_data, normalize in [
            ('seaborn_counts', cm, None),
            ('seaborn_normalized_true', cm_true, 'true'),
            ('seaborn_normalized_pred', cm_pred, 'pred')
        ]:
            fig, ax = plt.subplots(figsize=(10, 8))
            if normalize:
                sns.heatmap(cm_data, annot=True, fmt='.2f', cmap='Blues',
                           xticklabels=class_names, yticklabels=class_names, ax=ax)
            else:
                sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues',
                           xticklabels=class_names, yticklabels=class_names, ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            ax.set_title(f'Confusion Matrix ({normalize} normalized)' if normalize else 'Confusion Matrix (counts)')
            plt.tight_layout()
            fig.savefig(f'outputs/figures/{name}.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved: outputs/figures/{name}.png")

    # Print per-class metrics
    print("\nPer-class metrics:")
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = cm[i, :].sum()
        print(f"  {name}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, Support={support}")

    # Overall
    accuracy = np.trace(cm) / cm.sum()
    macro_f1 = np.mean([2 * (cm[i,i]/(cm[i,:].sum() if cm[i,:].sum()>0 else 1)) *
                         (cm[i,i]/(cm[:,i].sum() if cm[:,i].sum()>0 else 1)) /
                         ((cm[i,i]/(cm[i,:].sum() if cm[i,:].sum()>0 else 1)) +
                          (cm[i,i]/(cm[:,i].sum() if cm[:,i].sum()>0 else 1)))
                         if (cm[i,:].sum()>0 and cm[:,i].sum()>0) else 0 for i in range(5)])
    print(f"\nOverall Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")


if __name__ == '__main__':
    main()