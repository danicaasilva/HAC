#!/usr/bin/env python3
"""Main training script for ECG classification.

Usage:
    python train.py [--data_dir DATA_DIR] [--epochs EPOCHS] [--batch_size BATCH_SIZE]

This version uses PyTorch for training.
"""


import argparse
import os
import sys
import json
from datetime import datetime

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.loader import MITBIHLoader
from src.data.processor import ECGPreprocessor
from src.data.segmenter import HeartbeatSegmenter
from src.data.splitter import PatientIndependentSplitter, compute_class_weights
from src.models.pytorch_cnn import ECG1DCNN, create_pytorch_model
from src.training.pytorch_trainer import PyTorchTrainer
from src.visualization.evaluation import ECGEvaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train 1D CNN for ECG classification (PyTorch)'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data/raw/mit-bih',
        help='Path to MIT-BIH database'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs',
        help='Output directory for results'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Training batch size'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--pre_window',
        type=int,
        default=150,
        help='Pre-R-wave samples (default: 150 = 0.4s at 360Hz)'
    )
    parser.add_argument(
        '--post_window',
        type=int,
        default=150,
        help='Post-R-wave samples (default: 150 = 0.4s at 360Hz)'
    )
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--use_synthetic',
        action='store_true',
        help='Use synthetic data for testing (no MIT-BIH required)'
    )
    return parser.parse_args()


def create_synthetic_dataset(n_beats=5000, n_patients=20, beat_length=300, seed=42):
    """Create synthetic dataset for testing."""
    from src.data.synthetic_loader import create_test_dataset
    return create_test_dataset(n_beats, n_patients, beat_length, seed)


def main():
    """Main training function."""
    args = parse_args()

    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(f'{args.output_dir}/figures', exist_ok=True)

    print("=" * 60)
    print("ECG Classification Training Pipeline (PyTorch)")
    print("=" * 60)

    # Load or create data
    print("\n[1/6] Loading data...")
    if args.use_synthetic:
        print("    Using synthetic data for testing...")
        df = create_synthetic_dataset(
            n_beats=5000,
            n_patients=20,
            beat_length=300,
            seed=args.random_state
        )
        print(f"    Generated {len(df)} beats from {df['patient_id'].nunique()} patients")
    else:
        # Initialize components
        loader = MITBIHLoader(data_dir=args.data_dir)
        preprocessor = ECGPreprocessor(sampling_rate=360)
        segmenter = HeartbeatSegmenter(
            pre_window=args.pre_window,
            post_window=args.post_window
        )

        # Load and process data
        print("\n[2/6] Loading and processing data...")
        try:
            record_names = loader.list_available_records()
            print(f"    Found {len(record_names)} records")
        except FileNotFoundError as e:
            print(f"    ERROR: {e}")
            print("    Please download the MIT-BIH database first.")
            print("    You can download from: https://physionet.org/content/mitdb/")
            print("    Or run with --use_synthetic for testing.")
            return

        records_data = loader.load_all_records(record_names)

        # Segment heartbeats
        print(f"    Segmenting {len(records_data['record_names'])} records...")
        def mapper(symbol):
            return loader.map_to_aami_class(symbol)

        df = segmenter.segment_all_records(records_data, mapper)
        print(f"    Extracted {len(df)} heartbeats")

        # Preprocess signals
        print("    Preprocessing signals...")
        df['signal'] = df['signal'].apply(preprocessor.preprocess_signal)

    # Split data (patient-independent)
    print("\n[3/6] Splitting data (patient-independent)...")
    splitter = PatientIndependentSplitter(
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=args.random_state
    )

    train_df, val_df, test_df = splitter.split_dataframe(df)

    # Validate no overlap
    assert splitter.validate_no_overlap(train_df, val_df, test_df), "Patient overlap detected!"
    print(f"    Train: {len(train_df)} beats, {train_df['patient_id'].nunique()} patients")
    print(f"    Val:   {len(val_df)} beats, {val_df['patient_id'].nunique()} patients")
    print(f"    Test:  {len(test_df)} beats, {test_df['patient_id'].nunique()} patients")

    # Compute class weights for training
    print("\n[4/6] Computing class weights...")
    class_weights_dict = compute_class_weights(train_df)
    # Convert to list format for PyTorch
    class_weights_list = [class_weights_dict.get(k, 1.0) for k in ['N', 'S', 'V', 'F', 'Q']]
    # Cap extreme weights to prevent gradient explosion with FocalLoss
    import numpy as np
    class_weights_list = np.clip(class_weights_list, 0.5, 5.0).tolist()
    print(f"    Class weights (capped): {class_weights_list}")

    # Prepare data arrays
    print("\n[5/6] Preparing data arrays...")
    label_map = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4}
    inv_label_map = {v: k for k, v in label_map.items()}

    X_train = np.stack(train_df['signal'].values)
    y_train = np.array([label_map[l] for l in train_df['label'].values])
    X_val = np.stack(val_df['signal'].values)
    y_val = np.array([label_map[l] for l in val_df['label'].values])
    X_test = np.stack(test_df['signal'].values)
    y_test = np.array([label_map[l] for l in test_df['label'].values])

    # Reshape for CNN (batch, timesteps, channels)
    X_train = X_train.reshape(X_train.shape[0], -1, 1).astype(np.float32)
    X_val = X_val.reshape(X_val.shape[0], -1, 1).astype(np.float32)
    X_test = X_test.reshape(X_test.shape[0], -1, 1).astype(np.float32)
    print(f"    Input shape: {X_train.shape}")

    # Build and train model
    print("\n[6/6] Training model...")
    # Reduced dropout (0.5 -> 0.3) for smaller model
    model = ECG1DCNN(input_shape=(300, 1), num_classes=5, dropout_rate=0.3)
    trainer = PyTorchTrainer(
        model=model,
        output_dir=args.output_dir
    )

    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=20,                   # Reduced for quick iteration
        batch_size=64,               # Increased batch size for faster training
        lr=args.lr,
        class_weights=class_weights_list,
        weight_decay=1e-3,          # Stronger L2 regularization
        focal_gamma=1.0,            # Not used with use_focal=False
        use_focal=False,            # Use weighted CrossEntropy (more stable)
        use_weighted_sampler=False,  # Not needed with weighted loss
        verbose=True
    )

    # Evaluate
    print("\nEvaluating model...")
    metrics, predictions = trainer.evaluate(
        X_test, y_test,
        return_predictions=True
    )
    print(f"\nTest Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test Macro F1: {metrics['f1']:.4f}")
    print(f"Test Macro Precision: {metrics['precision']:.4f}")
    print(f"Test Macro Recall: {metrics['recall']:.4f}")

    # Save results
    print("\nSaving results...")

    # Save predictions
    pred_df = pd.DataFrame({
        'y_true': [inv_label_map[i] for i in y_test],
        'y_pred': [inv_label_map[p] for p in predictions],
        'patient_id': test_df['patient_id'].values,
        'record_name': test_df['record_name'].values,
    })
    pred_df.to_csv(f'{args.output_dir}/predictions.csv', index=False)

    # Save metrics
    metrics_json = {
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1': metrics['f1'],
        'precision_per_class': metrics['precision_per_class'],
        'recall_per_class': metrics['recall_per_class'],
        'f1_per_class': metrics['f1_per_class'],
    }
    with open(f'{args.output_dir}/metrics.json', 'w') as f:
        json.dump(metrics_json, f, indent=2)

    # Save training history
    with open(f'{args.output_dir}/history.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Generate and save plots
    try:
        from src.visualization.evaluation import plot_confusion_matrix
        evaluator = ECGEvaluator(class_names=['N', 'S', 'V', 'F', 'Q'])
        cm = evaluator.compute_confusion_matrix(y_test, predictions)

        fig_cm = plot_confusion_matrix(cm, ['N', 'S', 'V', 'F', 'Q'])
        fig_cm.savefig(f'{args.output_dir}/figures/confusion_matrix.png', dpi=150)
        print("    Saved confusion matrix plot")
    except ImportError as e:
        print(f"    Skipping plots ({e})")

    print(f"\nResults saved to {args.output_dir}/")
    print("\nTraining complete!")


if __name__ == '__main__':
    main()