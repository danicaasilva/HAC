# Project: Patient-Independent ECG Arrhythmia Classification Using 1D CNN

## Objective
Develop a five-class ECG heartbeat classification system using the MIT-BIH Arrhythmia Database.

## Technology Stack
- Python 3.11
- TensorFlow/Keras
- WFDB
- NumPy and Pandas
- SciPy
- Scikit-learn
- Matplotlib and Seaborn

## Core Requirements

1. Use the MIT-BIH Arrhythmia Database.
2. Extract individual heartbeats using the provided annotations.
3. Follow the AAMI five-class heartbeat classification scheme: N, S, V, F and Q.
4. Implement appropriate ECG signal preprocessing.
5. Use patient-independent training, validation and testing.
6. Prevent patient overlap across all data splits.
7. Handle class imbalance using training-only class weights or focal loss.
8. Build a 1D CNN for five-class classification.
9. Evaluate using accuracy, precision, recall, macro-F1 and confusion matrices.
10. Implement 1D Grad-CAM for model explainability.


## Important Constraints

- Never randomly split individual heartbeats across training and testing.
- Keep patient identifiers attached to every heartbeat.
- Do not use test data for model selection or hyperparameter tuning.
- Do not apply oversampling before splitting.
- Document all preprocessing decisions.
- Do not fabricate performance metrics.
- Clearly distinguish experimental results from clinical claims.

## Development Approach

Implement the project incrementally.
Test each module before proceeding to the next.
Keep the code modular, readable and reproducible.
Document assumptions and methodological decisions.