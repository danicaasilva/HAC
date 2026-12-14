# Patient-Independent ECG Arrhythmia Classification

A modular Python project for five-class ECG heartbeat classification using the MIT-BIH Arrhythmia Database and a 1D CNN architecture.

## Project Structure

```
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore patterns
├── train.py               # Main training script
├── PROJECT_CONTEXT.md     # Project requirements and constraints
├── CLAUDE.md              # This file
├── src/
│   ├── __init__.py
│   ├── data/             # Data loading and preprocessing
│   │   ├── loader.py      # MITBIHLoader class
│   │   ├── processor.py   # ECGPreprocessor class
│   │   ├── segmenter.py   # Heartbeat extraction
│   │   └── splitter.py    # Patient-independent splitting
│   ├── models/           # Model definitions
│   │   └── cnn.py         # 1D CNN architecture
│   ├── training/         # Training utilities
│   │   ├── trainer.py     # Training with callbacks
│   │   └── pipeline.py    # End-to-end pipeline
│   └── visualization/    # Evaluation and explainability
│       ├── gradcam.py     # 1D Grad-CAM
│       └── evaluation.py  # Metrics and plots
├── tests/               # Unit tests
│   └── test_data.py
└── references/           # Documentation and references
```

## Key Design Decisions

### Data Pipeline
1. **Patient Independence**: No patient appears in multiple splits (train/val/test)
2. **Signal Preprocessing**: Bandpass filtering (0.5-15 Hz), baseline removal, z-score normalization
3. **Segmentation**: 300-sample windows centered on R-peaks (0.4s pre/post at 360 Hz)
4. **Class Imbalance**: Handled via class weights computed from patient-level data

### Model Architecture
1. **1D CNN**: 4 convolutional blocks with batch normalization
2. **Global Average Pooling**: For sequence aggregation
3. **Dense Head**: Two dense layers with dropout for classification
4. **Output**: Softmax over 5 AAMI classes (N, S, V, F, Q)

### AAMI Class Mapping
- **N**: Normal (includes L, R, B, etc.)
- **S**: Supraventricular (A, a, J, S, e, f)
- **V**: Ventricular (V, /)
- **F**: Fusion (F)
- **Q**: Unclassifiable (Q, x, ?)

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Download MIT-BIH database to data/raw/mit-bih/
# Then run training
python train.py --data_dir data/raw/mit-bih --epochs 100

# Run tests
python -m pytest tests/ -v
```

## Constraints Compliance

- ✅ Patient-independent training, validation, testing
- ✅ No patient overlap across splits
- ✅ Class imbalance handled via class weights
- ✅ All preprocessing decisions documented
- ✅ Modular, reproducible code
- ✅ No test data used for training/selection