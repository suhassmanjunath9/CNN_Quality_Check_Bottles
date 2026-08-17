import json
from torchvision import transforms


# -----------------------------
# Load statistics
# -----------------------------

with open("Raw_data/data/bottle_stats.json", "r") as f:
    stats = json.load(f)

mean = stats["mean"]
std = stats["std"]


# -----------------------------
# Image transformation
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=mean,
        std=std
    )
])


 # for autoencoder


autoencoder_transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor()
])