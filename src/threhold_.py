import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
)


# ============================================================
# 1. LOAD RESULTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_FILE = (
    PROJECT_ROOT
    / "data"
    / "anomaly_results"
    / "resnet18_anomaly_scores.json"
)

with open(RESULT_FILE, "r") as f:
    data = json.load(f)

results = data["results"]


# ============================================================
# 2. GET LABELS + NEAREST-NEIGHBOR SCORES
# ============================================================

y_true = np.array([
    item["label"]
    for item in results
])

scores = np.array([
    item["nearest_score"]
    for item in results
])


# ============================================================
# 3. SEARCH FOR BEST THRESHOLD
# ============================================================

thresholds = np.linspace(
    scores.min(),
    scores.max(),
    1000
)

best_threshold = None
best_f1 = -1


for threshold in thresholds:

    # Higher score = defect
    y_pred = (
        scores >= threshold
    ).astype(int)

    current_f1 = f1_score(
        y_true,
        y_pred
    )

    if current_f1 > best_f1:

        best_f1 = current_f1
        best_threshold = threshold


# ============================================================
# 4. FINAL PREDICTIONS
# ============================================================

y_pred = (
    scores >= best_threshold
).astype(int)


# ============================================================
# 5. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)


print("\n========================================")
print("BEST THRESHOLD")
print("========================================")

print(
    f"Threshold: {best_threshold:.6f}"
)

print(
    f"F1 Score: {best_f1:.6f}"
)


print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

print(cm)


# ============================================================
# 6. CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "GOOD",
            "DEFECT"
        ]
    )
)


# ============================================================
# 7. EXPLAIN CONFUSION MATRIX
# ============================================================

tn, fp, fn, tp = cm.ravel()

print("\n========================================")
print("CONFUSION MATRIX DETAILS")
print("========================================")

print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)


# ============================================================
# 8. SAVE THRESHOLD
# ============================================================

threshold_file = (
    PROJECT_ROOT
    / "data"
    / "anomaly_results"
    / "model1_threshold.json"
)

threshold_data = {
    "method": "nearest_neighbor",
    "threshold": float(best_threshold),
    "f1_score": float(best_f1)
}

with open(threshold_file, "w") as f:
    json.dump(
        threshold_data,
        f,
        indent=4
    )


print("\n✅ Threshold saved to:")
print(threshold_file)