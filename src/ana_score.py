import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.models import resnet18, ResNet18_Weights


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "feature_stats"
    / "bottle_resnet18_features.json"
)

TEST_DIR = (
    PROJECT_ROOT
    / "Raw_data"
    / "bottle"
    / "test"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "anomaly_results"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "resnet18_anomaly_scores.json"
)


# ============================================================
# 2. LOAD SAVED GOOD FEATURES
# ============================================================

with open(FEATURE_FILE, "r") as f:
    feature_data = json.load(f)


# 20 good images × 512 features
normal_features = torch.tensor(
    feature_data["features"],
    dtype=torch.float32
)


# Mean normal feature vector
normal_mean = torch.tensor(
    feature_data["normal_mean"],
    dtype=torch.float32
)


print("Normal features shape:", normal_features.shape)
print("Normal mean shape:", normal_mean.shape)


# ============================================================
# 3. LOAD PRETRAINED RESNET18
# ============================================================

weights = ResNet18_Weights.DEFAULT

model = resnet18(weights=weights)


# Remove ImageNet classifier
model.fc = torch.nn.Identity()


# Freeze pretrained weights
for parameter in model.parameters():
    parameter.requires_grad = False


# Evaluation mode
model.eval()


# ResNet's expected preprocessing
preprocess = weights.transforms()


# ============================================================
# 4. FEATURE + ANOMALY SCORE FUNCTION
# ============================================================

def get_scores(image_path):

    # -----------------------------
    # Load image
    # -----------------------------

    image = Image.open(image_path).convert("RGB")


    # -----------------------------
    # Preprocess
    # -----------------------------

    image = preprocess(image)


    # Add batch dimension
    image = image.unsqueeze(0)


    # -----------------------------
    # Extract feature
    # -----------------------------

    with torch.no_grad():

        feature = model(image)


    # [1, 512] → [512]
    feature = feature.squeeze(0)


    # ========================================================
    # SCORE 1: DISTANCE FROM NORMAL MEAN
    # ========================================================

    mean_distance = torch.norm(
        feature - normal_mean
    )


    # ========================================================
    # SCORE 2: NEAREST GOOD IMAGE
    # ========================================================

    # Distance from test image to all 20 good images
    distances = torch.norm(
        normal_features - feature,
        dim=1
    )


    # Closest normal image
    nearest_distance = torch.min(distances)


    return (
        mean_distance.item(),
        nearest_distance.item()
    )


# ============================================================
# 5. PROCESS ALL TEST IMAGES
# ============================================================

categories = [
    "good",
    "broken_large",
    "broken_small",
    "contamination"
]


results = []


for category in categories:

    category_dir = TEST_DIR / category

    image_paths = sorted(
        [
            path
            for path in category_dir.iterdir()
            if path.suffix.lower()
            in [".png", ".jpg", ".jpeg"]
        ]
    )


    print("\n========================================")
    print("Processing:", category)
    print("Images:", len(image_paths))
    print("========================================")


    for image_path in image_paths:

        mean_score, nearest_score = get_scores(
            image_path
        )


        # 0 = GOOD
        # 1 = DEFECT
        label = 0 if category == "good" else 1


        results.append(
            {
                "image": image_path.name,
                "category": category,
                "label": label,
                "mean_score": mean_score,
                "nearest_score": nearest_score
            }
        )


        print(
            f"{image_path.name} | "
            f"Mean: {mean_score:.6f} | "
            f"Nearest: {nearest_score:.6f}"
        )


# ============================================================
# 6. CONVERT RESULTS TO ARRAYS
# ============================================================

labels = np.array(
    [
        result["label"]
        for result in results
    ]
)


mean_scores = np.array(
    [
        result["mean_score"]
        for result in results
    ]
)


nearest_scores = np.array(
    [
        result["nearest_score"]
        for result in results
    ]
)


# ============================================================
# 7. SEPARATE GOOD / DEFECT SCORES
# ============================================================

good_mean_scores = mean_scores[
    labels == 0
]

defect_mean_scores = mean_scores[
    labels == 1
]


good_nearest_scores = nearest_scores[
    labels == 0
]

defect_nearest_scores = nearest_scores[
    labels == 1
]


# ============================================================
# 8. STATISTICS
# ============================================================

print("\n")
print("========================================")
print("MEAN-DISTANCE METHOD")
print("========================================")

print("\nGOOD")

print("Count:", len(good_mean_scores))
print("Min:", np.min(good_mean_scores))
print("Max:", np.max(good_mean_scores))
print("Mean:", np.mean(good_mean_scores))
print("Median:", np.median(good_mean_scores))


print("\nDEFECT")

print("Count:", len(defect_mean_scores))
print("Min:", np.min(defect_mean_scores))
print("Max:", np.max(defect_mean_scores))
print("Mean:", np.mean(defect_mean_scores))
print("Median:", np.median(defect_mean_scores))


print("\n")
print("========================================")
print("NEAREST-NEIGHBOR METHOD")
print("========================================")

print("\nGOOD")

print("Count:", len(good_nearest_scores))
print("Min:", np.min(good_nearest_scores))
print("Max:", np.max(good_nearest_scores))
print("Mean:", np.mean(good_nearest_scores))
print("Median:", np.median(good_nearest_scores))


print("\nDEFECT")

print("Count:", len(defect_nearest_scores))
print("Min:", np.min(defect_nearest_scores))
print("Max:", np.max(defect_nearest_scores))
print("Mean:", np.mean(defect_nearest_scores))
print("Median:", np.median(defect_nearest_scores))


# ============================================================
# 9. ROC-AUC
# ============================================================

mean_auc = roc_auc_score(
    labels,
    mean_scores
)


nearest_auc = roc_auc_score(
    labels,
    nearest_scores
)


print("\n")
print("========================================")
print("ROC-AUC RESULTS")
print("========================================")

print(
    f"Mean-distance ROC-AUC: "
    f"{mean_auc:.6f}"
)

print(
    f"Nearest-neighbor ROC-AUC: "
    f"{nearest_auc:.6f}"
)


# ============================================================
# 10. DETERMINE WHICH METHOD IS BETTER
# ============================================================

if nearest_auc > mean_auc:

    best_method = "nearest_neighbor"
    best_auc = nearest_auc

else:

    best_method = "mean_distance"
    best_auc = mean_auc


print("\n========================================")
print("BEST METHOD")
print("========================================")

print("Method:", best_method)
print("ROC-AUC:", best_auc)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


output_data = {

    "model": "ResNet18",

    "reference": {
        "type": "good_training_features",
        "number_of_good_images": len(normal_features),
        "feature_dimension": 512
    },

    "methods": {

        "mean_distance": {
            "roc_auc": float(mean_auc)
        },

        "nearest_neighbor": {
            "roc_auc": float(nearest_auc)
        }

    },

    "best_method": best_method,

    "best_roc_auc": float(best_auc),

    "results": results
}


with open(
    OUTPUT_FILE,
    "w"
) as f:

    json.dump(
        output_data,
        f,
        indent=4
    )


# ============================================================
# 12. FINAL MESSAGE
# ============================================================

print("\n")
print("========================================")
print("✅ ANOMALY TESTING COMPLETED")
print("========================================")

print("Total images:", len(results))

print("Results saved to:")
print(OUTPUT_FILE)