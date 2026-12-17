

# ============================================================
# ZOMATO ORDER INTELLIGENCE
# PART B - STAGE 3: NEURAL NETWORK CHALLENGER
# TASKS 17, 18 AND 19
# ============================================================


# ============================================================
# 0. PROJECT ROOT PATH FIX
# ============================================================

import sys
import os
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.chdir(PROJECT_ROOT)


# ============================================================
# IMPORTS
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# TASK 17 - NEURAL NETWORK ARCHITECTURE
# ============================================================

class CancelMLP(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        self.output = nn.Linear(32, 1)

        self.relu = nn.ReLU()

        self.initialize_weights()

    def initialize_weights(self):

        for layer in [self.fc1, self.fc2, self.output]:

            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )

            nn.init.zeros_(layer.bias)

    def forward(self, x):

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = self.output(x)

        return x.squeeze(1)


# INPUT FEATURE COUNT

input_dim = 31

model = CancelMLP(input_dim)


# PARAMETER COUNT - FORMULA

linear_parameters = (
    (input_dim * 64 + 64)
    + (64 * 32 + 32)
    + (32 * 1 + 1)
)

batchnorm_parameters = (
    (64 * 2)
    + (32 * 2)
)

formula_count = linear_parameters + batchnorm_parameters


# PARAMETER COUNT - PYTORCH

pytorch_count = sum(
    p.numel()
    for p in model.parameters()
)


# VALIDATION

assert formula_count == pytorch_count

print("\n" + "=" * 55)
print("TASK 17 - NEURAL NETWORK ARCHITECTURE")
print("=" * 55)

print("Input features:", input_dim)
print("Linear parameters:", linear_parameters)
print("BatchNorm parameters:", batchnorm_parameters)
print("Formula parameter count:", formula_count)
print("PyTorch parameter count:", pytorch_count)

print("Parameter count assertion: PASS")

print("\nMODEL ARCHITECTURE:")
print(model)

print("\nTASK 17 COMPLETED")


# ============================================================
# TASK 18 - LOSS FUNCTION AND OPTIMIZER
# ============================================================

positive_count = 626
negative_count = 8942

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\n" + "=" * 55)
print("TASK 18 - LOSS AND OPTIMIZER")
print("=" * 55)

print("Positive samples:", positive_count)
print("Negative samples:", negative_count)
print("Positive class weight:", pos_weight.item())
print("Loss function:", criterion)
print("Optimizer:", optimizer)

print("\nTASK 18 COMPLETED")


# ============================================================
# TASK 19 - DATA LOADING AND TRAINING LOOP
# ============================================================


# ------------------------------------------------------------
# 1. LOAD STAGE 2 DATA AND SAVED PIPELINE
# ------------------------------------------------------------

print("\nLoading Stage 2 pipeline...")

pipeline = joblib.load("models/cancel_pipeline.joblib")

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

feature_transformer = pipeline.named_steps["features"]
preprocessor = pipeline.named_steps["preprocessor"]


# REUSE FITTED STAGE 2 TRANSFORMATIONS

X_train_features = feature_transformer.transform(train_df)
X_test_features = feature_transformer.transform(test_df)

X_train = preprocessor.transform(X_train_features)
X_test = preprocessor.transform(X_test_features)


# CONVERT SPARSE MATRICES TO DENSE ARRAYS

if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

if hasattr(X_test, "toarray"):
    X_test = X_test.toarray()


X_train = np.asarray(X_train, dtype=np.float32)
X_test = np.asarray(X_test, dtype=np.float32)

y_train = train_df["cancelled"].to_numpy(dtype=np.float32)
y_test = test_df["cancelled"].to_numpy(dtype=np.float32)


# VERIFY INPUT DIMENSION

assert X_train.shape[1] == input_dim
assert X_test.shape[1] == input_dim


# ------------------------------------------------------------
# 2. STRATIFIED TRAIN-VALIDATION SPLIT
# ------------------------------------------------------------

X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)


# ------------------------------------------------------------
# 3. CREATE PYTORCH DATASETS
# ------------------------------------------------------------

train_dataset = TensorDataset(
    torch.from_numpy(X_train_split),
    torch.from_numpy(y_train_split)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val),
    torch.from_numpy(y_val)
)


# ------------------------------------------------------------
# 4. CREATE DATALOADERS
# ------------------------------------------------------------

batch_size = 256

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)


# ------------------------------------------------------------
# 5. TRAINING FUNCTION
# ------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0

    for batch_X, batch_y in loader:

        optimizer.zero_grad()

        logits = model(batch_X)

        loss = criterion(logits, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(batch_y)

    return total_loss / len(loader.dataset)


# ------------------------------------------------------------
# 6. VALIDATION FUNCTION
# ------------------------------------------------------------

def validate_one_epoch(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for batch_X, batch_y in loader:

            logits = model(batch_X)

            loss = criterion(logits, batch_y)

            total_loss += loss.item() * len(batch_y)

    return total_loss / len(loader.dataset)


# ------------------------------------------------------------
# 7. VERIFY CONFIGURATION
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("TASK 19 - DATA LOADING AND TRAINING LOOP")
print("=" * 55)

print("Original training shape:", X_train.shape)
print("Training split shape:", X_train_split.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Batch size:", batch_size)

print("Training positives:", int(y_train_split.sum()))
print("Validation positives:", int(y_val.sum()))

print("Training negatives:", int(len(y_train_split) - y_train_split.sum()))
print("Validation negatives:", int(len(y_val) - y_val.sum()))


# ------------------------------------------------------------
# 8. VERIFY ONE TRAINING AND VALIDATION PASS
# ------------------------------------------------------------

train_loss = train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer
)

val_loss = validate_one_epoch(
    model,
    val_loader,
    criterion
)

print("\nOne-epoch training loss:", train_loss)
print("One-epoch validation loss:", val_loss)


# ------------------------------------------------------------
# 9. ASSERTIONS
# ------------------------------------------------------------

assert np.isfinite(train_loss)
assert np.isfinite(val_loss)

assert len(train_dataset) + len(val_dataset) == len(X_train)

assert X_train.shape[1] == 31
assert X_test.shape[1] == 31

print("\nAll Task 19 assertions: PASS")

print("\nTASK 19 COMPLETED")


# ============================================================
# END OF TASK 19
# ============================================================


# ============================================================
# TASK 20 - MODEL TRAINING, SCHEDULER AND EARLY STOPPING
# ============================================================

from sklearn.metrics import average_precision_score
import copy


# ------------------------------------------------------------
# 1. RESET MODEL AND OPTIMIZER
# ------------------------------------------------------------

# Start actual training with a fresh model.
# Task 19's one-epoch verification weights are not reused.

model = CancelMLP(input_dim)

# Calculate class weight using training split only
positive_train = int(y_train_split.sum())
negative_train = len(y_train_split) - positive_train

pos_weight = torch.tensor(
    [negative_train / positive_train],
    dtype=torch.float32
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\n" + "=" * 55)
print("TASK 20 - NEURAL NETWORK TRAINING")
print("=" * 55)

print("Training positives:", positive_train)
print("Training negatives:", negative_train)
print("Positive class weight:", pos_weight.item())


# ------------------------------------------------------------
# 2. LEARNING RATE SCHEDULER
# ------------------------------------------------------------

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)


# ------------------------------------------------------------
# 3. TRAINING CONFIGURATION
# ------------------------------------------------------------

max_epochs = 60
early_stopping_patience = 8

best_val_pr_auc = -1.0
best_epoch = 0
epochs_without_improvement = 0

best_model_state = None

history = []


# ------------------------------------------------------------
# 4. VALIDATION PREDICTION FUNCTION
# ------------------------------------------------------------

def get_validation_predictions(model, loader):

    model.eval()

    all_probabilities = []
    all_targets = []

    with torch.no_grad():

        for batch_X, batch_y in loader:

            logits = model(batch_X)

            probabilities = torch.sigmoid(logits)

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_targets.extend(
                batch_y.cpu().numpy()
            )

    return (
        np.asarray(all_targets),
        np.asarray(all_probabilities)
    )


# ------------------------------------------------------------
# 5. EPOCH TRAINING LOOP
# ------------------------------------------------------------

for epoch in range(1, max_epochs + 1):

    # Training
    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    # Validation loss
    val_loss = validate_one_epoch(
        model,
        val_loader,
        criterion
    )

    # Validation PR-AUC
    val_targets, val_probabilities = get_validation_predictions(
        model,
        val_loader
    )

    val_pr_auc = average_precision_score(
        val_targets,
        val_probabilities
    )

    # Scheduler monitors validation PR-AUC
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    # Store epoch results
    epoch_record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_pr_auc": val_pr_auc,
        "learning_rate": current_lr
    }

    history.append(epoch_record)

    print(
        f"Epoch {epoch:02d}/{max_epochs} | "
        f"Train Loss: {train_loss:.5f} | "
        f"Val Loss: {val_loss:.5f} | "
        f"Val PR-AUC: {val_pr_auc:.5f} | "
        f"LR: {current_lr:.6f}"
    )

    # --------------------------------------------------------
    # BEST MODEL CHECK
    # --------------------------------------------------------

    if val_pr_auc > best_val_pr_auc + 1e-6:

        best_val_pr_auc = val_pr_auc
        best_epoch = epoch

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

        print("  -> New best model found!")

    else:

        epochs_without_improvement += 1

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if epochs_without_improvement >= early_stopping_patience:

        print(
            "\nEarly stopping triggered at epoch:",
            epoch
        )

        break


# ------------------------------------------------------------
# 6. RESTORE BEST MODEL
# ------------------------------------------------------------

assert best_model_state is not None

model.load_state_dict(best_model_state)

model.eval()

print("\n" + "=" * 55)
print("TRAINING COMPLETED")
print("=" * 55)

print("Total epochs completed:", len(history))
print("Best epoch:", best_epoch)
print("Best validation PR-AUC:", best_val_pr_auc)


# ------------------------------------------------------------
# 7. SAVE BEST MODEL
# ------------------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

model_path = "models/cancel_mlp.pt"

torch.save(
    model.state_dict(),
    model_path
)

print("\nBest model saved:", model_path)


# ------------------------------------------------------------
# 8. RELOAD MODEL AND VERIFY PREDICTIONS
# ------------------------------------------------------------

reloaded_model = CancelMLP(input_dim)

reloaded_state = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

reloaded_model.load_state_dict(reloaded_state)

reloaded_model.eval()

model.eval()

verification_X = torch.from_numpy(
    X_val[:32]
)

with torch.no_grad():

    original_logits = model(verification_X)

    reloaded_logits = reloaded_model(verification_X)

max_logit_difference = torch.max(
    torch.abs(original_logits - reloaded_logits)
).item()

print("\nMODEL RELOAD VERIFICATION")

print("Original logits shape:", original_logits.shape)
print("Reloaded logits shape:", reloaded_logits.shape)
print("Maximum logit difference:", max_logit_difference)

assert torch.allclose(
    original_logits,
    reloaded_logits,
    atol=1e-6,
    rtol=0
)

print("Reload verification: PASS")


# ------------------------------------------------------------
# 9. SAVE TRAINING HISTORY REPORT
# ------------------------------------------------------------

report_path = "reports/partB_neural_challenger.md"

report_lines = [
    "# Part B - Stage 3: Neural Network Challenger",
    "",
    "## Task 20 - Training Results",
    "",
    f"- Maximum epochs: {max_epochs}",
    f"- Epochs completed: {len(history)}",
    f"- Best epoch: {best_epoch}",
    f"- Best validation PR-AUC: {best_val_pr_auc:.6f}",
    f"- Early stopping patience: {early_stopping_patience}",
    f"- Batch size: {batch_size}",
    f"- Optimizer: Adam",
    f"- Initial learning rate: 0.001",
    f"- Loss function: BCEWithLogitsLoss",
    f"- Positive class weight: {pos_weight.item():.6f}",
    "",
    "### Epoch History",
    "",
    "| Epoch | Train Loss | Validation Loss | Validation PR-AUC | Learning Rate |",
    "|---:|---:|---:|---:|---:|"
]

for record in history:

    report_lines.append(
        f"| {record['epoch']} "
        f"| {record['train_loss']:.6f} "
        f"| {record['val_loss']:.6f} "
        f"| {record['val_pr_auc']:.6f} "
        f"| {record['learning_rate']:.6f} |"
    )

report_lines.extend([
    "",
    "### Model Saving and Reload Verification",
    "",
    f"- Saved model: `{model_path}`",
    f"- Maximum logit difference after reload: "
    f"{max_logit_difference:.10f}",
    "- Reload verification: PASS",
    ""
])

with open(report_path, "a", encoding="utf-8") as file:

    file.write("\n".join(report_lines))

print("\nTraining report saved:", report_path)

print("\nTASK 20 COMPLETED")


# ============================================================
# TASK 21 - FINAL MODEL COMPARISON
# ============================================================

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)


# ------------------------------------------------------------
# 1. LOAD TRAINED NEURAL NETWORK
# ------------------------------------------------------------

print("\n" + "=" * 55)
print("TASK 21 - FINAL MODEL COMPARISON")
print("=" * 55)

final_mlp = CancelMLP(input_dim)

final_mlp.load_state_dict(
    torch.load(
        "models/cancel_mlp.pt",
        map_location="cpu",
        weights_only=True
    )
)

final_mlp.eval()


# ------------------------------------------------------------
# 2. NEURAL NETWORK VALIDATION PROBABILITIES
# ------------------------------------------------------------

with torch.no_grad():

    val_logits = final_mlp(
        torch.from_numpy(X_val)
    )

    val_probabilities = torch.sigmoid(
        val_logits
    ).numpy()


# ------------------------------------------------------------
# 3. SELECT NEURAL NETWORK THRESHOLD
# USING VALIDATION DATA ONLY
# ------------------------------------------------------------

FN_COST = 120
FP_COST = 15

threshold_candidates = np.unique(
    np.concatenate([
        np.array([0.0, 1.0]),
        val_probabilities
    ])
)

best_mlp_threshold = None
best_validation_cost = float("inf")

for threshold in threshold_candidates:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val.astype(int),
        val_predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FN_COST
        + fp * FP_COST
    )

    if total_cost < best_validation_cost:

        best_validation_cost = total_cost
        best_mlp_threshold = float(threshold)


# ------------------------------------------------------------
# 4. NEURAL NETWORK TEST PREDICTIONS
# ------------------------------------------------------------

with torch.no_grad():

    test_logits = final_mlp(
        torch.from_numpy(X_test)
    )

    mlp_test_probabilities = torch.sigmoid(
        test_logits
    ).numpy()


mlp_test_predictions = (
    mlp_test_probabilities >= best_mlp_threshold
).astype(int)


# ------------------------------------------------------------
# 5. LOAD LOGISTIC REGRESSION PIPELINE
# ------------------------------------------------------------

logistic_pipeline = joblib.load(
    "models/cancel_pipeline.joblib"
)

with open(
    "models/cancel_threshold.json",
    "r",
    encoding="utf-8"
) as file:

    threshold_info = json.load(file)


logistic_threshold = float(
    threshold_info["threshold"]
)


# ------------------------------------------------------------
# 6. LOGISTIC REGRESSION TEST PREDICTIONS
# ------------------------------------------------------------

logistic_test_probabilities = (
    logistic_pipeline.predict_proba(test_df)[:, 1]
)

logistic_test_predictions = (
    logistic_test_probabilities >= logistic_threshold
).astype(int)


# ------------------------------------------------------------
# 7. COMMON EVALUATION FUNCTION
# ------------------------------------------------------------

def evaluate_model(
    model_name,
    y_true,
    probabilities,
    predictions,
    threshold
):

    tn, fp, fn, tp = confusion_matrix(
        y_true.astype(int),
        predictions,
        labels=[0, 1]
    ).ravel()

    pr_auc = average_precision_score(
        y_true,
        probabilities
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    total_cost = (
        fn * FN_COST
        + fp * FP_COST
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "model": model_name,
        "threshold": threshold,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_per_1000": cost_per_1000
    }


# ------------------------------------------------------------
# 8. EVALUATE BOTH MODELS ON SAME TEST SET
# ------------------------------------------------------------

mlp_results = evaluate_model(
    "Neural Network (MLP)",
    y_test,
    mlp_test_probabilities,
    mlp_test_predictions,
    best_mlp_threshold
)

logistic_results = evaluate_model(
    "Logistic Regression",
    y_test,
    logistic_test_probabilities,
    logistic_test_predictions,
    logistic_threshold
)


# ------------------------------------------------------------
# 9. DISPLAY COMPARISON
# ------------------------------------------------------------

comparison = pd.DataFrame([
    logistic_results,
    mlp_results
])

print("\nVALIDATION THRESHOLD SELECTION")

print("Neural Network threshold:", best_mlp_threshold)
print("Neural Network validation cost:", best_validation_cost)

print("\nTEST SET MODEL COMPARISON")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ------------------------------------------------------------
# 10. DISPLAY CONFUSION MATRICES
# ------------------------------------------------------------

print("\nLOGISTIC REGRESSION CONFUSION MATRIX")

print(
    confusion_matrix(
        y_test.astype(int),
        logistic_test_predictions,
        labels=[0, 1]
    )
)

print("\nNEURAL NETWORK CONFUSION MATRIX")

print(
    confusion_matrix(
        y_test.astype(int),
        mlp_test_predictions,
        labels=[0, 1]
    )
)


# ------------------------------------------------------------
# 11. AUTOMATIC MODEL OBSERVATION
# ------------------------------------------------------------

print("\nMODEL OBSERVATIONS")

if mlp_results["pr_auc"] > logistic_results["pr_auc"]:

    print("Neural Network has higher test PR-AUC.")

else:

    print("Logistic Regression has equal or higher test PR-AUC.")


if mlp_results["cost_per_1000"] < logistic_results["cost_per_1000"]:

    print("Neural Network has lower test operating cost.")

else:

    print("Logistic Regression has equal or lower test operating cost.")


# ------------------------------------------------------------
# 12. WRITE TASK 21 REPORT
# ------------------------------------------------------------

report_lines = [
    "",
    "## Task 21 - Final Model Comparison",
    "",
    "Both models were evaluated on the same untouched test set.",
    "",
    f"- Logistic Regression threshold: {logistic_threshold:.6f}",
    f"- Neural Network threshold: {best_mlp_threshold:.6f}",
    f"- Neural Network validation cost: "
    f"INR {best_validation_cost:.2f}",
    "",
    "### Test Set Results",
    "",
    "| Metric | Logistic Regression | Neural Network |",
    "|---|---:|---:|",
]

metrics_to_report = [
    ("PR-AUC", "pr_auc"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("Threshold", "threshold"),
    ("Cost per 1000 orders (INR)", "cost_per_1000"),
    ("True Negatives", "tn"),
    ("False Positives", "fp"),
    ("False Negatives", "fn"),
    ("True Positives", "tp")
]

for label, key in metrics_to_report:

    report_lines.append(
        f"| {label} "
        f"| {logistic_results[key]:.6f} "
        f"| {mlp_results[key]:.6f} |"
    )


report_lines.extend([
    "",
    "### Confusion Matrices",
    "",
    "**Logistic Regression**",
    "",
    f"- TN: {logistic_results['tn']}",
    f"- FP: {logistic_results['fp']}",
    f"- FN: {logistic_results['fn']}",
    f"- TP: {logistic_results['tp']}",
    "",
    "**Neural Network**",
    "",
    f"- TN: {mlp_results['tn']}",
    f"- FP: {mlp_results['fp']}",
    f"- FN: {mlp_results['fn']}",
    f"- TP: {mlp_results['tp']}",
    "",
    "### Model Recommendation",
    ""
])


# Select recommendation using test results as descriptive evidence.
# Final model choice should also consider interpretability and cost.

if (
    mlp_results["pr_auc"] > logistic_results["pr_auc"]
    and mlp_results["cost_per_1000"] < logistic_results["cost_per_1000"]
):

    recommendation = (
        "The Neural Network is the stronger predictive challenger "
        "on this test set, with higher PR-AUC and lower operating cost. "
        "However, Logistic Regression remains easier to interpret and "
        "maintain. The final production choice should consider whether "
        "the neural network's performance improvement justifies its "
        "additional complexity."
    )

elif (
    logistic_results["pr_auc"] > mlp_results["pr_auc"]
    and logistic_results["cost_per_1000"] <= mlp_results["cost_per_1000"]
):

    recommendation = (
        "Logistic Regression is the preferred model because it provides "
        "equal or better operating cost and higher PR-AUC. It is also "
        "simpler to interpret, explain and maintain. The Neural Network "
        "does not demonstrate enough improvement to justify additional "
        "complexity in this comparison."
    )

else:

    recommendation = (
        "The models show a trade-off between ranking quality and "
        "operating cost. Logistic Regression is simpler and more "
        "interpretable, while the Neural Network provides a different "
        "performance profile. The production decision should prioritize "
        "the business cost of false negatives and false positives, "
        "along with the required interpretability."
    )


report_lines.extend([
    recommendation,
    "",
    "Note: Neural Network threshold was selected on validation data. "
    "Logistic Regression uses the previously selected Stage 2 threshold. "
    "Neither threshold was tuned on the test set.",
    ""
])


with open(
    "reports/partB_neural_challenger.md",
    "a",
    encoding="utf-8"
) as file:

    file.write("\n".join(report_lines))


# ------------------------------------------------------------
# 13. FINAL ASSERTIONS
# ------------------------------------------------------------

assert len(mlp_test_probabilities) == len(y_test)
assert len(logistic_test_probabilities) == len(y_test)

assert np.all(np.isfinite(mlp_test_probabilities))
assert np.all(np.isfinite(logistic_test_probabilities))

assert 0 <= best_mlp_threshold <= 1

print("\nComparison report updated:")
print("reports/partB_neural_challenger.md")

print("\nAll Task 21 assertions: PASS")

print("\nTASK 21 COMPLETED")

# ============================================================
# END OF PART B - STAGE 3
# ============================================================
