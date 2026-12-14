#!/usr/bin/env python3
"""Grad-CAM analysis for trained ECG model."""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from scipy import interpolate

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.pytorch_cnn import ECG1DCNN
from src.training.pytorch_trainer import PyTorchTrainer
from src.visualization.gradcam import PyTorchGradCAM1D


def main():
    # Load the trained model
    print("Loading model...")
    model = ECG1DCNN(input_shape=(300, 1), num_classes=5, dropout_rate=0.3)
    model.load_state_dict(torch.load('outputs/best_model.pt', map_location='cpu'))
    model.eval()

    # Get the target layer (last conv layer = conv4)
    target_layer = model.conv4

    # Initialize Grad-CAM
    gradcam = PyTorchGradCAM1D(model, target_layer)

    # Load test predictions to find interesting samples
    import pandas as pd
    pred_df = pd.read_csv('outputs/predictions.csv')
    print(f"Loaded {len(pred_df)} test predictions")
    print(f"True classes: {pred_df['y_true'].value_counts().to_dict()}")
    print(f"Pred classes: {pred_df['y_pred'].value_counts().to_dict()}")

    # We need the original test signals. Let's re-run data loading to get them.
    # For now, let's find some specific samples to visualize.
    # Find indices where prediction is correct for each class
    class_names = ['N', 'S', 'V', 'F', 'Q']

    # Since we don't have X_test saved, let's load the data again
    print("\nReloading test data...")
    from src.data.loader import MITBIHLoader
    from src.data.processor import ECGPreprocessor
    from src.data.segmenter import HeartbeatSegmenter
    from src.data.splitter import PatientIndependentSplitter

    loader = MITBIHLoader(data_dir='data/raw/mit-bih')
    preprocessor = ECGPreprocessor(sampling_rate=360)
    segmenter = HeartbeatSegmenter(pre_window=150, post_window=150)

    record_names = loader.list_available_records()
    records_data = loader.load_all_records(record_names)

    def mapper(symbol):
        return loader.map_to_aami_class(symbol)

    df = segmenter.segment_all_records(records_data, mapper)
    df['signal'] = df['signal'].apply(preprocessor.preprocess_signal)

    splitter = PatientIndependentSplitter(
        train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42
    )
    _, _, test_df = splitter.split_dataframe(df)

    label_map = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4}
    X_test = np.stack(test_df['signal'].values)
    y_test = np.array([label_map[l] for l in test_df['label'].values])
    X_test = X_test.reshape(X_test.shape[0], -1, 1).astype(np.float32)

    print(f"Test data shape: {X_test.shape}")

    # Get predictions on test set
    trainer = PyTorchTrainer(model=model, output_dir='outputs')
    metrics, predictions = trainer.evaluate(X_test, y_test, return_predictions=True)

    # Find correctly classified samples for each class
    for class_idx, class_name in enumerate(class_names):
        correct_mask = (y_test == class_idx) & (predictions == class_idx)
        correct_indices = np.where(correct_mask)[0]

        if len(correct_indices) > 0:
            # Take first correctly classified sample
            sample_idx = correct_indices[0]
            signal = X_test[sample_idx].squeeze()
            true_label = class_names[y_test[sample_idx]]
            pred_label = class_names[predictions[sample_idx]]

            print(f"\nGenerating Grad-CAM for {true_label} (correctly predicted as {pred_label})...")

            # Compute heatmap for the true class
            input_tensor = torch.tensor(X_test[sample_idx:sample_idx+1], dtype=torch.float32)
            heatmap = gradcam.compute_heatmap(input_tensor, class_idx=class_idx)

            # Plot
            fig, ax = plt.subplots(figsize=(14, 4))

            # Resample heatmap to match signal length
            if len(heatmap) != len(signal):
                x_orig = np.linspace(0, 1, len(heatmap))
                x_new = np.linspace(0, 1, len(signal))
                f = interpolate.interp1d(x_orig, heatmap, kind='linear')
                heatmap = f(x_new)

            # Plot signal with heatmap overlay
            x = np.arange(len(signal))
            colors = plt.cm.jet(heatmap)

            for i in range(len(signal) - 1):
                ax.plot(x[i:i+2], signal[i:i+2], color=colors[i], linewidth=1.5)

            ax.set_xlabel('Time (samples)')
            ax.set_ylabel('Amplitude (normalized)')
            ax.set_title(f'Grad-CAM: True={true_label}, Pred={pred_label}')

            # Add colorbar
            sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=0, vmax=1))
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax)
            cbar.set_label('Attribution')

            plt.tight_layout()
            plt.savefig(f'outputs/figures/gradcam_{class_name}.png', dpi=150)
            plt.close()

            print(f"  Saved: outputs/figures/gradcam_{class_name}.png")
        else:
            print(f"\nNo correctly classified samples for class {class_name}")

    # Also generate some misclassified examples for N->S confusion (most common)
    print("\nGenerating misclassified examples...")
    for true_class, pred_class in [(0, 1), (2, 0), (4, 0)]:  # N->S, V->N, Q->N
        true_name = class_names[true_class]
        pred_name = class_names[pred_class]
        mask = (y_test == true_class) & (predictions == pred_class)
        indices = np.where(mask)[0]

        if len(indices) > 0:
            sample_idx = indices[0]
            signal = X_test[sample_idx].squeeze()

            print(f"  Generating for {true_name} -> {pred_name}...")

            # Heatmap for true class
            input_tensor = torch.tensor(X_test[sample_idx:sample_idx+1], dtype=torch.float32)
            heatmap_true = gradcam.compute_heatmap(input_tensor, class_idx=true_class)
            heatmap_pred = gradcam.compute_heatmap(input_tensor, class_idx=pred_class)

            fig, axes = plt.subplots(2, 1, figsize=(14, 6))

            for heatmap, ax, title in [(heatmap_true, axes[0], f'True class ({true_name})'),
                                        (heatmap_pred, axes[1], f'Predicted class ({pred_name})')]:
                if len(heatmap) != len(signal):
                    x_orig = np.linspace(0, 1, len(heatmap))
                    x_new = np.linspace(0, 1, len(signal))
                    f = interpolate.interp1d(x_orig, heatmap, kind='linear')
                    heatmap = f(x_new)

                x = np.arange(len(signal))
                colors = plt.cm.jet(heatmap)
                for i in range(len(signal) - 1):
                    ax.plot(x[i:i+2], signal[i:i+2], color=colors[i], linewidth=1.5)
                ax.set_xlabel('Time (samples)')
                ax.set_ylabel('Amplitude')
                ax.set_title(title)

            plt.tight_layout()
            plt.savefig(f'outputs/figures/gradcam_misclassified_{true_name}_to_{pred_name}.png', dpi=150)
            plt.close()

            print(f"    Saved: outputs/figures/gradcam_misclassified_{true_name}_to_{pred_name}.png")

    print("\nGrad-CAM analysis complete!")


if __name__ == '__main__':
    main()