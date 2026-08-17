from torch.utils.data import DataLoader

from data_set import MVTecDataset
from data_tensor import transform, autoencoder_transform


train_dataset = MVTecDataset(
    root_dir="Raw_data/bottle",
    transform=autoencoder_transform,
    split="train"
)

test_dataset = MVTecDataset(
    root_dir="Raw_data/bottle",
    transform=autoencoder_transform,
    split="test"
)


train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)


# -----------------------------
# Inspect one batch
# -----------------------------

X_batch, y_batch = next(iter(train_loader))
X_test , y_test = next(iter(test_loader))

print("✅ Data loaded successfully")