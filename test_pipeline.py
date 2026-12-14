#!/usr/bin/env python3
"""Quick test of the ECG classification pipeline using synthetic data and PyTorch."""


import os
import sys
import json
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import create_test_dataset
from src.data.splitter import PatientIndependentSplitter, compute_class_weights
from src.models.pytorch_cnn import ECG1DCNN
from src.training.pytorch_trainer import PyTorchTrainer
from src.visualization.evaluation import ECGEvaluator


def main():
    """Run a quick test of the pipeline."""
    print("=" * 60)
    print("ECG Classification Pipeline Test (PyTorch)")
    print("=" * 60)

    # Create output directory
    output_dir = "outputs"
    os.makedirs(f'{output_dir}/figures', exist_ok=True)

    # Step 1: Create synthetic test data
    print("\n[1/6] Creating synthetic test data...")
    df = create_test_dataset(n_beats=500, n_patients=10, beat_length=300, seed=42)
    print(f"    Generated {len(df)} beats from {df['patient_id'].nunique()} patients")

    # Step 2: Split data (patient-independent)
    print("\n[2/6] Splitting data (patient-independent)...")
    splitter = PatientIndependentSplitter(
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=42
    )
    train_df, val_df, test_df = splitter.split_dataframe(df)

    # Validate no overlap
    assert splitter.validate_no_overlap(train_df, val_df, test_df), "Patient overlap detected!"
    print(f"    Train: {len(train_df)} beats, {train_df['patient_id'].nunique()} patients")
    print(f"    Val:   {len(val_df)} beats, {val_df['patient_id'].nunique()} patients")
    print(f"    Test:  {len(test_df)} beats, {test_df['patient_id'].nunique()} patients")

    # Step 3: Compute class weights
    print("\n[3/6] Computing class weights...")
    label_map = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4}
    inv_label_map = {v: k for k, v in label_map.items()}
    class_weights_dict = compute_class_weights(train_df)
    # Convert to list format for PyTorch (index-based)
    class_weights_list = [class_weights_dict.get(k, 1.0) for k in ['N', 'S', 'V', 'F', 'Q']]
    print(f"    Class weights: {class_weights_list}")

    # Step 4: Prepare data arrays
    print("\n[4/6] Preparing data arrays...")
    X_train = np.stack(train_df['signal'].values)
    y_train = train_df['label'].values
    X_val = np.stack(val_df['signal'].values)
    y_val = val_df['label'].values
    X_test = np.stack(test_df['signal'].values)
    y_test = test_df['label'].values

    # Encode labels
    y_train_enc = np.array([label_map[l] for l in y_train])
    y_val_enc = np.array([label_map[l] for l in y_val])
    y_test_enc = np.array([label_map[l] for l in y_test])

    # Reshape for CNN
    X_train = X_train.reshape(X_train.shape[0], -1, 1).astype(np.float32)
    X_val = X_val.reshape(X_val.shape[0], -1, 1).astype(np.float32)
    X_test = X_test.reshape(X_test.shape[0], -1, 1).astype(np.float32)
    print(f"    Input shape: {X_train.shape}")

    # Step 5: Build and train model
    print("\n[5/6] Training model...")
    pipeline = PyTorchTrainer(
        model=ECG1DCNN(input_shape=(300, 1), num_classes=5),
        output_dir=output_dir
    )

    history = pipeline.train(
        X_train, y_train_enc,
        X_val, y_val_enc,
        epochs=50,
        batch_size=32,
        class_weights=class_weights_list,
        verbose=True
    )

    # Step 6: Evaluate
    print("\n[6/6] Evaluating model...")
    metrics, predictions = pipeline.evaluate(
        X_test, y_test_enc,
        return_predictions=True
    )
    print(f"\nTest Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test Macro F1: {metrics['f1']:.4f}")
    print(f"Test Macro Precision: {metrics['precision']:.4f}")
    print(f"Test Macro Recall: {metrics['recall']:.4f}")

    # Save results
    print("\nSaving results...")

    # Predictions CSV
    pred_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': [inv_label_map[p] for p in predictions],
        'patient_id': test_df['patient_id'].values,
        'record_name': test_df['record_name'].values,
    })
    pred_df.to_csv(f'{output_dir}/predictions.csv', index=False)

    # Metrics JSON
    evaluator = ECGEvaluator(class_names=['N', 'S', 'V', 'F', 'Q'])
    metrics_json = {
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1': metrics['f1'],
        'confusion_matrix': evaluator.compute_confusion_matrix(y_test_enc, predictions).tolist(),
    }
    with open(f'{output_dir}/metrics.json', 'w') as f:
        json.dump(metrics_json, f, indent=2)

    print(f"\nResults saved to {output_dir}/")
    print("\nTraining complete!")


if __name__ == '__main__':
    main()