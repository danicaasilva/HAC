# Patient-Independent ECG Arrhythmia Classification
## Internship Project Report

**Project**: Five-class ECG Heartbeat Classification using 1D CNN  
**Database**: MIT-BIH Arrhythmia Database  
**Framework**: PyTorch  
**Duration**: Internship Period  

---

## 1. Project Overview

### 1.1 Objective
Build a patient-independent ECG arrhythmia classifier that generalizes to unseen patients, using the MIT-BIH Arrhythmia Database with AAMI EC57 five-class mapping (N, S, V, F, Q).

### 1.2 Key Constraints
- **Patient independence**: No patient appears in multiple splits (train/val/test)
- **Class imbalance handling**: Severe imbalance (N: 73%, S: 1.4%, V: 5.7%, F: 0.06%, Q: 8%)
- **Reproducibility**: Modular code, fixed seeds, documented preprocessing

---

## 2. Data Pipeline

### 2.1 Data Loading (`src/data/loader.py`)
**Implementation**: `MITBIHLoader` class using WFDB library

**Steps**:
1. Download MIT-BIH database to `data/raw/mit-bih/`
2. Load all 48 records with annotations
3. Map AAMI symbols to 5 classes:
   - **N (Normal)**: N, L, R, B, e, j
   - **S (Supraventricular)**: A, a, J, S, f
   - **V (Ventricular)**: V, E
   - **F (Fusion)**: F
   - **Q (Unclassifiable)**: Q, /, ?, x

**Learning**: 
- Symbol `?` was missing from initial mapping → added to Q class
- WFDB returns annotations as sample indices + symbols

**Shortcoming**: 
- Some rare symbols (Q, ?, x) have very few samples (<50 each)
- Class F (Fusion) only 19 test samples → unreliable evaluation

---

### 2.2 Signal Preprocessing (`src/data/processor.py`)
**Implementation**: `ECGPreprocessor` class

**Pipeline**:
1. **Bandpass filter**: 4th-order zero-phase Butterworth (0.5–15 Hz)
   - Removes baseline wander (<0.5 Hz) and high-frequency noise (>15 Hz)
2. **Z-score normalization**: Per-record (mean=0, std=1)
   - Critical for patient independence — prevents leakage of patient-specific amplitude scales

**Learning**:
- Zero-phase filtering (`filtfilt`) avoids phase distortion
- Per-record normalization > global normalization for patient independence

**Shortcoming**:
- Fixed filter parameters may not optimize for all morphologies
- No adaptive filtering for noise-heavy records

---

### 2.3 Heartbeat Segmentation (`src/data/segmenter.py`)
**Implementation**: `HeartbeatSegmenter` class

**Parameters**:
- Pre-R window: 150 samples (0.42s at 360 Hz)
- Post-R window: 150 samples (0.42s)
- Total: 300 samples (0.83s)

**Method**:
- Extract windows centered on annotated R-peaks
- Discard beats near record edges
- Map annotation symbols via loader's AAMI mapper

**Learning**:
- 300 samples captures full QRS + context
- R-peak centering aligns morphologies across patients

**Shortcoming**:
- Fixed window doesn't adapt to heart rate variability
- No quality check for noisy segments

---

### 2.4 Patient-Independent Splitting (`src/data/splitter.py`)
**Implementation**: `PatientIndependentSplitter` class

**Strategy**:
- Group by `patient_id` (record name)
- Random shuffle patients (seed=42)
- Split: 60% train / 20% val / 20% test
- **Validation**: `validate_no_overlap()` asserts zero patient intersection

**Result** (48 patients):
| Split | Patients | Beats |
|-------|----------|-------|
| Train | 29 | ~70,000 |
| Val | 10 | ~23,000 |
| Test | 9 | ~23,500 |

**Learning**:
- Patient-level splitting prevents data leakage (critical for clinical validity)
- Beat-level class weights computed from train split only

**Shortcoming**:
- Small patient count (48) → high variance in split composition
- Some classes (F) may be absent from val/test by chance

---

### 2.5 Class Weight Computation
**Initial Approach (Bug)**: Patient-dominant class weighting
- Each patient → single dominant class
- Weight = 1 / patient_count_per_class
- **Result**: V and F classes completely missing → weight=1.0 (default)

**Fixed Approach**: Beat-level inverse frequency
```python
weights[c] = total_beats / (n_classes * count_c)
```
**Result (capped at 5×)**:
| Class | Raw Weight | Capped Weight |
|-------|-----------|---------------|
| N | 0.23 | 0.50 |
| S | 4.31 | 4.31 |
| V | 3.12 | 3.12 |
| F | 16.87 | 5.00 |
| Q | 8.22 | 5.00 |

**Learning**:
- Beat-level weights essential — patient-level loses minority classes
- Capping prevents gradient explosion with Focal Loss
- Weighted CrossEntropy more stable than Focal Loss for this imbalance

---

## 3. Model Architecture (`src/models/pytorch_cnn.py`)

### 3.1 Final Architecture (44K parameters)

```
Input: (batch, 300, 1) → permute → (batch, 1, 300)

Conv Block 1: Conv1d(1→16, k=3) + BN + ReLU + Dropout(0.3) + MaxPool(2)
    → (batch, 16, 150)

Conv Block 2: Conv1d(16→32, k=3) + BN + ReLU + Dropout(0.3) + MaxPool(2)
    → (batch, 32, 75)

Conv Block 3: Conv1d(32→64, k=3) + BN + ReLU + Dropout(0.3) + MaxPool(2)
    → (batch, 64, 37)

Conv Block 4: Conv1d(64→128, k=3) + BN + ReLU + Dropout(0.3)
    → (batch, 128, 37)  [NO POOL]

Global Average Pooling → (batch, 128)

FC1: Linear(128→64) + BN + ReLU + Dropout(0.3)
FC2: Linear(64→32) + BN + ReLU + Dropout(0.3)
FC3: Linear(32→5) → Logits
```

### 3.2 Architecture Evolution

| Version | Params | Dropout | Pools | Result |
|---------|--------|---------|-------|--------|
| v1 (Initial) | 172K | 0.7 | 4 | Severe overfit (90% train, 18% val) |
| v2 (Reduced) | 86K | 0.5 | 4 | Still overfit |
| **v3 (Final)** | **44K** | **0.3** | **3** | **78% test acc, 71% val acc** |

**Key Changes**:
1. Channel reduction: 32→16, 64→32, 128→64, 256→128
2. Dense layers: 256→128→64 → 128→64→32
3. Removed 1 MaxPool layer (receptive field preservation)
4. Dropout: 0.7 → 0.3 (underfitting risk with small model)

**Learning**:
- Overparameterization hurts with limited patient-diverse data
- Fewer pooling layers preserves temporal resolution for ECG
- Moderate dropout (0.3) balances regularization vs capacity

**Shortcoming**:
- No residual connections (could help gradient flow)
- Fixed kernel size (3) — multi-scale kernels may capture morphology better

---

## 4. Training Pipeline (`src/training/pytorch_trainer.py`)

### 4.1 Loss Functions Explored

| Loss | Configuration | Result |
|------|---------------|--------|
| CrossEntropy | No weights | 8.4% acc (collapsed to majority) |
| Weighted CE | Capped weights (5×) | **78.3% acc** ✓ |
| Focal Loss (γ=2) | Beat weights | Collapsed (model predicts all S) |
| Focal Loss (γ=1) | Capped weights | Unstable |
| Focal + Sampler | γ=1, sampler | Collapsed |

**Final Choice**: **Weighted CrossEntropyLoss** with capped class weights

**Why Focal Loss Failed**:
- Extreme weight for F (16.9×) × γ=2 → gradient explosion
- Minority class gradients dominated → unstable optimization
- Even with capped weights, Focal Loss provided no benefit over weighted CE

### 4.2 Sampler Exploration

| Sampler | Result |
|---------|--------|
| WeightedRandomSampler | Unstable with Focal Loss; no gain with weighted CE |
| Standard shuffle | **Stable, best results** |

**Learning**: Weighted loss alone sufficient; sampler adds variance without benefit.

### 4.3 Training Configuration (Final)

```python
epochs = 50 (early stopping patience=10)
batch_size = 64
lr = 0.001 (AdamW)
weight_decay = 1e-3
class_weights = [0.5, 4.31, 3.12, 5.0, 5.0]  # capped
loss = nn.CrossEntropyLoss(weight=class_weights)
```

### 4.4 Callbacks
- **Early stopping**: patience=10 on val loss
- **Model checkpointing**: Save best val loss to `outputs/best_model.pt`
- **TensorBoard logging** (optional)

---

## 5. Results

### 5.1 Final Metrics (Test Set, 23,496 beats)

| Metric | Value |
|--------|-------|
| **Accuracy** | **78.3%** |
| **Macro F1** | **0.303** |
| Macro Precision | 0.302 |
| Macro Recall | 0.312 |

### 5.2 Per-Class Performance

| Class | Support | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| **N (Normal)** | 19,532 | 0.905 | 0.898 | **0.902** |
| **V (Ventricular)** | 1,494 | 0.455 | 0.422 | **0.438** |
| **S (Supraventricular)** | 374 | 0.064 | 0.168 | **0.093** |
| **Q (Unclassifiable)** | 2,077 | 0.088 | 0.074 | **0.080** |
| **F (Fusion)** | 19 | 0.000 | 0.000 | **0.000** |

### 5.3 Confusion Analysis

**Main Confusions**:
- N → S: Normal beats misclassified as Supraventricular
- V → N: Ventricular beats misclassified as Normal  
- Q → N: Unclassifiable beats misclassified as Normal
- S → N/Q: Supraventricular confused with Normal/Unclassifiable

**Root Cause**: 
- Extreme class imbalance (N = 83% of test)
- Morphological similarity: S/V/Q often resemble N variants
- Insufficient minority class samples for robust features

---

## 6. Explainability: Grad-CAM (`src/visualization/gradcam.py`)

### 6.1 Implementation
- **PyTorchGradCAM1D**: Hook-based gradient capture on last conv layer (conv4)
- Computes: `ReLU(Σ_c α_c × A_c)` where `α_c = GAP(∂y/∂A_c)`
- Heatmap resampled to 300-sample signal length

### 6.2 Generated Visualizations
| File | Description |
|------|-------------|
| `gradcam_N.png` | Correct Normal — attention on QRS complex |
| `gradcam_S.png` | Correct S — attention on P-wave/QRS morphology |
| `gradcam_V.png` | Correct V — attention on wide QRS, absent P-wave |
| `gradcam_Q.png` | Correct Q — attention on noisy/ambiguous regions |
| `gradcam_misclassified_N_to_S.png` | True N vs Pred S attention comparison |
| `gradcam_misclassified_V_to_N.png` | True V vs Pred N attention comparison |
| `gradcam_misclassified_Q_to_N.png` | True Q vs Pred N attention comparison |

### 6.3 Findings
- Correct N: Strong activation on R-peak
- Correct V: Activation on wide QRS complex (>120ms)
- Misclassified N→S: Model attends to P-wave region (S-characteristic) despite normal QRS
- Misclassified V→N: Model misses wide QRS, focuses on R-peak only

**Learning**: Grad-CAM validates model learns physiologically relevant features.

---

## 7. Key Learnings

### 7.1 Data Leakage Prevention
- **Patient-independent splitting is non-negotiable** for clinical ML
- Per-record normalization prevents amplitude leakage
- Class weights computed from train split only

### 7.2 Class Imbalance Strategies
| Strategy | Effectiveness |
|----------|---------------|
| Weighted CrossEntropy (capped) | ✅ Best — stable, effective |
| Focal Loss | ❌ Unstable with extreme weights |
| WeightedRandomSampler | ❌ No added benefit, adds variance |
| Oversampling minority | Not tried — risk of overfitting duplicates |

**Practical Rule**: Cap weights at 5–10×; use weighted CE over Focal Loss for tabular/1D data.

### 7.3 Model Capacity vs Data Diversity
- 48 patients ≠ 48,000 independent samples
- Effective sample size ≈ number of patients for generalization
- Small model (44K) > Large model (172K) for this setting

### 7.4 Evaluation Pitfalls
- Accuracy misleading with imbalance (83% N → 83% baseline)
- **Macro F1** is the correct metric
- Per-class analysis essential — overall metrics hide failures
- F class (19 samples) statistically unreliable — report with caveat

### 7.5 PyTorch vs TensorFlow
- Migrated mid-project from Keras to PyTorch
- PyTorch: More flexible for custom losses, Grad-CAM, weighted samplers
- TensorBoard integration optional but useful

---

## 8. Shortcomings & Future Work

### 8.1 Critical Shortcomings

| Issue | Impact | Mitigation |
|-------|--------|------------|
| **S/V/F/Q F1 < 0.44** | Clinically unacceptable for deployment | Two-stage approach (see below) |
| **F class unevaluable** | Cannot assess fusion beat detection | Collect more data / merge with V |
| **Single-lead only** | Limited clinical utility | Add lead II or multi-lead |
| **No temporal context** | Single-beat classification | Sequence models (LSTM/Transformer) |

### 8.2 Proposed Improvements

#### Two-Stage Classification (Recommended for Report)
```
Stage 1: Binary (Normal vs Abnormal) — High recall on abnormal
    ↓
Stage 2: Multi-class (S/V/F/Q) on abnormal beats only
```
- Reduces N dominance in Stage 2
- Clinically aligned: "Flag abnormal → diagnose type"

#### Architecture Enhancements
- **Residual connections**: Deeper networks without degradation
- **Multi-scale kernels**: Parallel 3/5/7 kernels for morphology
- **Attention pooling**: Learnable weighting vs GAP

#### Data Augmentation
- Time warping, amplitude scaling, noise injection
- MixUp/CutMix for 1D signals
- Synthetic minority generation (SMOTE for time series)

#### Training Strategies
- **Class-balanced loss** (Cui et al., 2019): Effective number weighting
- **Label smoothing**: Reduces overconfidence on majority
- **Curriculum learning**: Easy (N/V) → Hard (S/F/Q)

---

## 9. Reproducibility Checklist

- [x] Fixed random seeds (numpy, torch, python): `seed=42`
- [x] Patient-independent splits with validation
- [x] Class weights computed from train only
- [x] Model checkpointing on val loss
- [x] Requirements pinned: `requirements.txt`
- [x] Modular code structure
- [x] Grad-CAM visualization code
- [x] Unit tests: `tests/test_data.py`

**Run Training**:
```bash
pip install -r requirements.txt
python train.py --data_dir data/raw/mit-bih --epochs 50
```

**Run Grad-CAM**:
```bash
python gradcam_analysis.py
```

---

## 10. Project Structure Summary

```
D:\HAC\
├── train.py                    # Main entry point
├── gradcam_analysis.py         # Explainability script
├── requirements.txt            # Dependencies
├── CLAUDE.md                   # Project documentation
├── PROJECT_CONTEXT.md          # Requirements
├── INTERNSHIP_REPORT.md        # This report
├── outputs/
│   ├── best_model.pt          # Trained weights
│   ├── metrics.json           # Test metrics
│   ├── history.json           # Training curves
│   ├── predictions.csv        # Per-beat predictions
│   └── figures/
│       ├── confusion_matrix.png
│       ├── gradcam_N.png
│       ├── gradcam_S.png
│       ├── gradcam_V.png
│       ├── gradcam_Q.png
│       ├── gradcam_misclassified_N_to_S.png
│       ├── gradcam_misclassified_V_to_N.png
│       └── gradcam_misclassified_Q_to_N.png
├── src/
│   ├── data/
│   │   ├── loader.py          # MITBIHLoader
│   │   ├── processor.py       # ECGPreprocessor
│   │   ├── segmenter.py       # HeartbeatSegmenter
│   │   ├── splitter.py        # PatientIndependentSplitter
│   │   └── synthetic_loader.py
│   ├── models/
│   │   └── pytorch_cnn.py     # ECG1DCNN (44K params)
│   ├── training/
│   │   ├── pytorch_trainer.py # Trainer with callbacks
│   │   └── pipeline.py
│   └── visualization/
│       ├── gradcam.py         # 1D Grad-CAM (TF + PyTorch)
│       └── evaluation.py      # Metrics + plotting
└── tests/
    └── test_data.py           # Unit tests
```

---

## 11. Conclusion

This project delivered a **patient-independent 5-class ECG classifier** achieving **78.3% accuracy / 0.30 macro F1** on the MIT-BIH database. The pipeline correctly prevents data leakage through patient-level splitting and per-record normalization.

**Main achievement**: Robust, reproducible pipeline with explainability (Grad-CAM) suitable for academic reporting.

**Main limitation**: Poor minority class performance (S/F/Q F1 < 0.1) due to fundamental data scarcity — not solvable by architecture alone.

**Recommended path forward**: Two-stage binary→multi-class approach, which aligns with clinical workflow and mitigates class imbalance by removing Normal dominance in the diagnostic stage.

---

