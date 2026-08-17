import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# 2. GET IMAGE PATH FROM COMMAND LINE
# ============================================================

if len(sys.argv) < 2:

    print("\nUsage:")
    print(
        'python src\\pred.py "path\\to\\image.png"'
    )

    sys.exit(1)


IMAGE_PATH = Path(sys.argv[1])


# If relative path was supplied,
# make it relative to the project root.

if not IMAGE_PATH.is_absolute():

    IMAGE_PATH = PROJECT_ROOT / IMAGE_PATH


if not IMAGE_PATH.exists():

    print("\n❌ Image not found:")
    print(IMAGE_PATH)

    sys.exit(1)


# ============================================================
# 3. OTHER PATHS
# ============================================================

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "feature_stats"
    / "bottle_resnet18_features.json"
)

MODEL2_FILE = (
    PROJECT_ROOT
    / "models"
    / "defect_classifier_resnet18_finetuned.pth"
)

THRESHOLD_FILE = (
    PROJECT_ROOT
    / "data"
    / "anomaly_results"
    / "model1_threshold.json"
)


# ============================================================
# 4. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# 5. LOAD GOOD FEATURE BANK
# ============================================================

with open(FEATURE_FILE, "r") as f:

    feature_data = json.load(f)


normal_features = torch.tensor(
    feature_data["features"],
    dtype=torch.float32
)


# ============================================================
# 6. LOAD MODEL 1 THRESHOLD
# ============================================================

with open(THRESHOLD_FILE, "r") as f:

    threshold_data = json.load(f)


threshold = threshold_data["threshold"]


# ============================================================
# 7. LOAD RESNET18 FEATURE EXTRACTOR
# ============================================================

weights = ResNet18_Weights.DEFAULT

model1 = resnet18(
    weights=weights
)

# Remove ImageNet classifier
model1.fc = nn.Identity()

model1 = model1.to(device)

model1.eval()


# ResNet preprocessing
preprocess = weights.transforms()


# ============================================================
# 8. LOAD IMAGE
# ============================================================

image = Image.open(
    IMAGE_PATH
).convert("RGB")


image_tensor = preprocess(
    image
)


image_tensor = (
    image_tensor
    .unsqueeze(0)
    .to(device)
)


# ============================================================
# 9. EXTRACT FEATURE
# ============================================================

with torch.no_grad():

    test_feature = model1(
        image_tensor
    )


test_feature = (
    test_feature
    .squeeze(0)
    .cpu()
)


# ============================================================
# 10. MODEL 1 — NEAREST NEIGHBOR
# ============================================================

distances = torch.norm(
    normal_features - test_feature,
    dim=1
)


nearest_distance = torch.min(
    distances
).item()


# ============================================================
# 11. MODEL 1 DECISION
# ============================================================

is_defect = (
    nearest_distance >= threshold
)


print("\n========================================")
print("MODEL 1 — ANOMALY DETECTION")
print("========================================")

print(
    "Image:",
    IMAGE_PATH.name
)

print(
    f"Anomaly score: "
    f"{nearest_distance:.6f}"
)

print(
    f"Threshold: "
    f"{threshold:.6f}"
)


if not is_defect:

    print("Status: GOOD")

    print("\n========================================")
    print("FINAL QUALITY INSPECTION RESULT")
    print("========================================")

    print("✅ GOOD BOTTLE")
    print("No defect classification required.")

    sys.exit(0)


print("Status: DEFECT")


# ============================================================
# 12. LOAD MODEL 2
# ============================================================

model2 = resnet18(
    weights=None
)


model2.fc = nn.Linear(
    512,
    3
)


model2.load_state_dict(
    torch.load(
        MODEL2_FILE,
        map_location=device
    )
)


model2 = model2.to(device)

model2.eval()


# ============================================================
# 13. MODEL 2 PREDICTION
# ============================================================

with torch.no_grad():

    outputs = model2(
        image_tensor
    )


probabilities = torch.softmax(
    outputs,
    dim=1
)


confidence, prediction = torch.max(
    probabilities,
    dim=1
)


prediction = prediction.item()

confidence = confidence.item()


# ============================================================
# 14. DEFECT CLASSES
# ============================================================

class_names = [
    "broken_large",
    "broken_small",
    "contamination"
]


predicted_class = class_names[
    prediction
]


# ============================================================
# 15. FINAL RESULT
# ============================================================

print("\n========================================")
print("MODEL 2 — DEFECT CLASSIFICATION")
print("========================================")

print(
    "Defect type:",
    predicted_class
)

print(
    f"Confidence: "
    f"{confidence * 100:.2f}%"
)


print("\n========================================")
print("FINAL QUALITY INSPECTION RESULT")
print("========================================")

print("Status: DEFECT")

print(
    "Defect:",
    predicted_class
)

print(
    f"Confidence: "
    f"{confidence * 100:.2f}%"
)

print("========================================")