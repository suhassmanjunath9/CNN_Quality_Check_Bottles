import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_ROOT / "Raw_data" / "bottle" / "train" / "good"

OUTPUT_DIR = PROJECT_ROOT / "data" / "feature_stats"
OUTPUT_FILE = OUTPUT_DIR / "bottle_resnet18_features.json"


# ============================================================
# 2. LOAD PRETRAINED RESNET18
# ============================================================

weights = ResNet18_Weights.DEFAULT

model = resnet18(weights=weights)


# Remove the ImageNet classifier
# 512 features will now be returned
model.fc = torch.nn.Identity()


# Freeze ResNet weights
for parameter in model.parameters():
    parameter.requires_grad = False


# Evaluation mode
model.eval()


# ============================================================
# 3. RESNET PREPROCESSING
# ============================================================

preprocess = weights.transforms()


# ============================================================
# 4. FIND ALL GOOD IMAGES
# ============================================================

image_paths = sorted(
    [
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ]
)

print("Number of good images:", len(image_paths))


# ============================================================
# 5. EXTRACT FEATURES
# ============================================================

all_features = []
image_names = []


with torch.no_grad():

    for image_path in image_paths:

        # Load image
        image = Image.open(image_path).convert("RGB")

        # ResNet preprocessing
        image = preprocess(image)

        # Add batch dimension
        image = image.unsqueeze(0)

        # Extract 512-dimensional feature
        feature = model(image)

        # Remove batch dimension
        feature = feature.squeeze(0)

        # Store feature
        all_features.append(feature)

        # Store filename
        image_names.append(image_path.name)

        print(
            f"Processed: {image_path.name} "
            f"→ {feature.shape}"
        )


# ============================================================
# 6. STACK ALL FEATURES
# ============================================================

all_features_tensor = torch.stack(all_features)

print("\nAll features shape:")
print(all_features_tensor.shape)


# ============================================================
# 7. CALCULATE MEAN FEATURE VECTOR
# ============================================================

normal_mean = all_features_tensor.mean(dim=0)

print("\nNormal mean shape:")
print(normal_mean.shape)


# ============================================================
# 8. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 9. PREPARE DATA FOR JSON
# ============================================================

feature_data = {

    "model": "ResNet18",

    "feature_dimension": 512,

    "num_good_images": len(image_paths),

    "image_names": image_names,

    "features": all_features_tensor.tolist(),

    "normal_mean": normal_mean.tolist()
}


# ============================================================
# 10. SAVE JSON
# ============================================================

with open(OUTPUT_FILE, "w") as f:

    json.dump(
        feature_data,
        f,
        indent=4
    )


print("\n====================================")
print("✅ Feature extraction completed")
print("====================================")

print("Images processed:", len(image_paths))
print("Feature shape:", all_features_tensor.shape)
print("Mean feature shape:", normal_mean.shape)

print("\nSaved to:")
print(OUTPUT_FILE)