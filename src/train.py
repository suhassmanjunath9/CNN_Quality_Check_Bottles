import torch
import torch.nn as nn
import torch.optim as optim

from data_load import train_loader
from model1 import ConvAutoencoder


# -----------------------------
# Model
# -----------------------------

model_auto = ConvAutoencoder()


# -----------------------------
# Loss
# -----------------------------

criterion = nn.MSELoss()


# -----------------------------
# Optimizer
# -----------------------------

optimizer = optim.Adam(
    model_auto.parameters(),
    lr=0.001
)


# -----------------------------
# Training
# -----------------------------

epochs = 27

for epoch in range(epochs):

    model_auto.train()

    total_loss = 0

    for images, labels in train_loader:

        # Forward pass
        reconstructed = model_auto(images)

        # Compare reconstructed image
        # with original image
        loss = criterion(reconstructed, images)

        # Clear old gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {average_loss:.6f}"
    )


#------------------------------------------
#Save the state and check points of model
#------------------------------------------


from pathlib import Path

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

checkpoint = {
    "epoch": epoch + 1,
    "model_state_dict": model_auto.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": average_loss
}

torch.save(
    checkpoint,
    model_dir / "bottle_autoencoder_checkpoint_new1.pth"
)

print("✅ Checkpoint saved successfully")