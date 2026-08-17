import torch
import torch.nn as nn

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_DIR = (
    PROJECT_ROOT
    / "Raw_data"
    / "bottle"
    / "test"
)

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_FILE = (
    MODEL_DIR
    / "defect_classifier_resnet18_finetuned.pth"
)


# ============================================================
# 2. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ============================================================
# 3. CLASSES
# ============================================================

class_names = [
    "broken_large",
    "broken_small",
    "contamination"
]

class_to_idx = {
    "broken_large": 0,
    "broken_small": 1,
    "contamination": 2
}

print("\nClass mapping:")
print(class_to_idx)


# ============================================================
# 4. PRETRAINED RESNET
# ============================================================

weights = ResNet18_Weights.DEFAULT


# ============================================================
# 5. TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.RandomResizedCrop(
        224,
        scale=(0.85, 1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = weights.transforms()


# ============================================================
# 6. COLLECT ALL DEFECT IMAGES
# ============================================================

samples = []

class_counts = {}


for class_name in class_names:

    class_dir = TEST_DIR / class_name

    image_paths = sorted(
        [
            path
            for path in class_dir.iterdir()
            if path.suffix.lower()
            in [".png", ".jpg", ".jpeg"]
        ]
    )

    label = class_to_idx[class_name]

    class_counts[class_name] = len(image_paths)

    print(
        f"{class_name}: {len(image_paths)} images"
    )

    for image_path in image_paths:

        samples.append(
            (
                image_path,
                label
            )
        )


print("\nTotal images:", len(samples))


# ============================================================
# 7. CHECK CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

for class_name in class_names:

    print(
        class_name,
        ":",
        class_counts[class_name]
    )


# ============================================================
# 8. STRATIFIED SPLIT
# ============================================================

paths = [
    item[0]
    for item in samples
]

labels = [
    item[1]
    for item in samples
]


train_paths, val_paths, train_labels, val_labels = (
    train_test_split(
        paths,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )
)


train_samples = list(
    zip(
        train_paths,
        train_labels
    )
)

val_samples = list(
    zip(
        val_paths,
        val_labels
    )
)


print("\nDataset split:")

print(
    "Training:",
    len(train_samples)
)

print(
    "Validation:",
    len(val_samples)
)


# ============================================================
# 9. DATASET CLASS
# ============================================================

class DefectDataset(Dataset):

    def __init__(
        self,
        samples,
        transform=None
    ):

        self.samples = samples
        self.transform = transform


    def __len__(self):

        return len(self.samples)


    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(
            image_path
        ).convert("RGB")


        if self.transform:

            image = self.transform(image)


        return image, label


# ============================================================
# 10. DATASETS
# ============================================================

train_dataset = DefectDataset(
    train_samples,
    transform=train_transform
)

val_dataset = DefectDataset(
    val_samples,
    transform=val_transform
)


# ============================================================
# 11. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)


# ============================================================
# 12. LOAD RESNET18
# ============================================================

model = resnet18(
    weights=weights
)


# ============================================================
# 13. FREEZE EVERYTHING
# ============================================================

for parameter in model.parameters():

    parameter.requires_grad = False


# ============================================================
# 14. UNFREEZE LAST RESNET BLOCK
# ============================================================

for parameter in model.layer4.parameters():

    parameter.requires_grad = True


# ============================================================
# 15. REPLACE CLASSIFIER
# ============================================================

model.fc = nn.Linear(
    512,
    3
)


# Classifier is trainable
for parameter in model.fc.parameters():

    parameter.requires_grad = True


model = model.to(device)


# ============================================================
# 16. LOSS
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 17. OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    filter(
        lambda parameter:
        parameter.requires_grad,
        model.parameters()
    ),
    lr=0.0001
)


# ============================================================
# 18. TRAINING
# ============================================================

epochs = 20

best_val_accuracy = 0.0


for epoch in range(epochs):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    running_loss = 0.0

    train_correct = 0
    train_total = 0


    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()

        optimizer.step()


        running_loss += loss.item()


        _, predicted = torch.max(
            outputs,
            1
        )


        train_total += labels.size(0)

        train_correct += (
            predicted == labels
        ).sum().item()


    train_accuracy = (
        100
        * train_correct
        / train_total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_correct = 0
    val_total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)


            outputs = model(
                images
            )


            _, predicted = torch.max(
                outputs,
                1
            )


            val_total += labels.size(0)

            val_correct += (
                predicted == labels
            ).sum().item()


    val_accuracy = (
        100
        * val_correct
        / val_total
    )


    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: "
        f"{running_loss / len(train_loader):.4f} "
        f"| Train Acc: "
        f"{train_accuracy:.2f}% "
        f"| Val Acc: "
        f"{val_accuracy:.2f}%"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_FILE
        )

        print(
            "   ✅ Best model saved"
        )


# ============================================================
# 19. LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=device
    )
)

model.eval()


# ============================================================
# 20. VALIDATION PREDICTIONS
# ============================================================

all_labels = []
all_predictions = []


with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(
            images
        )


        _, predictions = torch.max(
            outputs,
            1
        )


        all_labels.extend(
            labels.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# ============================================================
# 21. RESULTS
# ============================================================

print("\n========================================")
print("BEST VALIDATION ACCURACY")
print("========================================")

print(
    f"{best_val_accuracy:.2f}%"
)


print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print(cm)


print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        zero_division=0
    )
)


print("\n========================================")
print("✅ MODEL 2 COMPLETED")
print("========================================")

print("Model saved to:")
print(MODEL_FILE)