# Part B - Stage 3: Neural Network Challenger

## Task 20 - Training Results

- Maximum epochs: 60
- Epochs completed: 18
- Best epoch: 10
- Best validation PR-AUC: 0.229502
- Early stopping patience: 8
- Batch size: 256
- Optimizer: Adam
- Initial learning rate: 0.001
- Loss function: BCEWithLogitsLoss
- Positive class weight: 14.277445

### Epoch History

| Epoch | Train Loss | Validation Loss | Validation PR-AUC | Learning Rate |
|---:|---:|---:|---:|---:|
| 1 | 1.254301 | 1.152637 | 0.175215 | 0.001000 |
| 2 | 1.135039 | 1.101310 | 0.199592 | 0.001000 |
| 3 | 1.088743 | 1.081933 | 0.209913 | 0.001000 |
| 4 | 1.057155 | 1.071252 | 0.219616 | 0.001000 |
| 5 | 1.030261 | 1.068271 | 0.224926 | 0.001000 |
| 6 | 1.013394 | 1.068304 | 0.224306 | 0.001000 |
| 7 | 0.990340 | 1.065886 | 0.228736 | 0.001000 |
| 8 | 0.976598 | 1.068401 | 0.225769 | 0.001000 |
| 9 | 0.960458 | 1.077520 | 0.223770 | 0.001000 |
| 10 | 0.947340 | 1.072489 | 0.229502 | 0.001000 |
| 11 | 0.933563 | 1.087150 | 0.227137 | 0.001000 |
| 12 | 0.919296 | 1.090693 | 0.225268 | 0.001000 |
| 13 | 0.901452 | 1.095283 | 0.222191 | 0.001000 |
| 14 | 0.897089 | 1.100825 | 0.225072 | 0.000500 |
| 15 | 0.882771 | 1.106820 | 0.220443 | 0.000500 |
| 16 | 0.869078 | 1.111720 | 0.221747 | 0.000500 |
| 17 | 0.864740 | 1.116901 | 0.218238 | 0.000500 |
| 18 | 0.854158 | 1.126721 | 0.218379 | 0.000250 |

### Model Saving and Reload Verification

- Saved model: `models/cancel_mlp.pt`
- Maximum logit difference after reload: 0.0000000000
- Reload verification: PASS

## Task 21 - Final Model Comparison

Both models were evaluated on the same untouched test set.

- Logistic Regression threshold: 0.100000
- Neural Network threshold: 0.671301
- Neural Network validation cost: INR 10095.00

### Test Set Results

| Metric | Logistic Regression | Neural Network |
|---|---:|---:|
| PR-AUC | 0.335988 | 0.262251 |
| Precision | 0.216590 | 0.246795 |
| Recall | 0.598726 | 0.490446 |
| Threshold | 0.100000 | 0.671301 |
| Cost per 1000 orders (INR) | 5292.642140 | 5487.040134 |
| True Negatives | 1895.000000 | 2000.000000 |
| False Positives | 340.000000 | 235.000000 |
| False Negatives | 63.000000 | 80.000000 |
| True Positives | 94.000000 | 77.000000 |

### Confusion Matrices

**Logistic Regression**

- TN: 1895
- FP: 340
- FN: 63
- TP: 94

**Neural Network**

- TN: 2000
- FP: 235
- FN: 80
- TP: 77

### Model Recommendation

Logistic Regression is the preferred model because it provides equal or better operating cost and higher PR-AUC. It is also simpler to interpret, explain and maintain. The Neural Network does not demonstrate enough improvement to justify additional complexity in this comparison.

Note: Neural Network threshold was selected on validation data. Logistic Regression uses the previously selected Stage 2 threshold. Neither threshold was tuned on the test set.
