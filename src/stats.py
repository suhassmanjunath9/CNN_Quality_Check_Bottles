from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms

# -----------------------------------
# Dataset path
# -----------------------------------

DATA_DIR = Path("Raw_data/bottle/train/good")

# Convert images to tensors [C, H, W]
to_tensor = transforms.ToTensor()

channel_sum = torch.zeros(3)
channel_squared_sum = torch.zeros(3)
total_pixels = 0

# -----------------------------------
# Read every training image
# -----------------------------------

for image_path in DATA_DIR.glob("*.png"):

    image = Image.open(image_path).convert("RGB")

    tensor = to_tensor(image)

    # tensor shape:
    # [3, H, W]

    channel_sum += tensor.sum(dim=(1, 2))

    channel_squared_sum += (tensor ** 2).sum(dim=(1, 2))

    total_pixels += tensor.shape[1] * tensor.shape[2]

# -----------------------------------
# Calculate mean
# -----------------------------------

mean = channel_sum / total_pixels

# -----------------------------------
# Calculate standard deviation
# -----------------------------------

std = torch.sqrt(
    (channel_squared_sum / total_pixels) - (mean ** 2)
)

# -----------------------------------
# Results
# -----------------------------------

print("Mean:", mean)
print("Std :", std)
import json

stats = {
    "mean": mean.tolist(),
    "std": std.tolist()
}

output_path = Path("Raw_data/data/bottle_stats.json")

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump(stats, f, indent=4)

print(f"Stats saved to: {output_path}")