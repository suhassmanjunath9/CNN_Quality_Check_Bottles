import torch
import torch.nn as nn

from data_load import test_loader
from model1 import ConvAutoencoder


# --------------------------------
# Load model
# --------------------------------

model = ConvAutoencoder()

checkpoint = torch.load(
    "models/bottle_autoencoder_checkpoint_new1.pth"
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# --------------------------------
# Loss function
# --------------------------------

criterion = nn.MSELoss(reduction="none")


# --------------------------------
# Calculate reconstruction errors
# --------------------------------

errors = []
labels = []

with torch.no_grad():

    for images, batch_labels in test_loader:

        reconstructed = model(images)

        # Calculate pixel-wise error
        loss = criterion(reconstructed, images)

        # Average error for each image
        loss = loss.mean(dim=(1, 2, 3))

        errors.extend(loss.tolist())
        labels.extend(batch_labels.tolist())

import numpy as np 
# --------------------------------
# Print results
# --------------------------------

print("Number of test images:", len(errors))

print("\nFirst 10 reconstruction errors:")

for error, label in zip(errors[:10], labels[:10]):

    print(
        f"Label: {label} | "
        f"Reconstruction Error: {error:.6f}"
    )

good_errors = [
    error for error, label in zip(errors, labels)
    if label == 0
]

defect_errors = [
    error for error, label in zip(errors, labels)
    if label == 1
]

print("\n========== GOOD ==========")

print("Count:", len(good_errors))
print("Min:", np.min(good_errors))
print("Max:", np.max(good_errors))
print("Mean:", np.mean(good_errors))
print("Median:", np.median(good_errors))


print("\n========== DEFECT ==========")

print("Count:", len(defect_errors))
print("Min:", np.min(defect_errors))
print("Max:", np.max(defect_errors))
print("Mean:", np.mean(defect_errors))
print("Median:", np.median(defect_errors))