from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


class MVTecDataset(Dataset):

    def __init__(self, root_dir, transform=None, split="train"):

        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split

        self.images = []
        self.labels = []

        if split == "train":

            good_dir = self.root_dir / "train" / "good"

            for image_path in good_dir.glob("*.png"):
                self.images.append(image_path)
                self.labels.append(0)

        elif split == "test":

            test_dir = self.root_dir / "test"

            for folder in test_dir.iterdir():

                if not folder.is_dir():
                    continue

                label = 0 if folder.name == "good" else 1

                for image_path in folder.glob("*.png"):
                    self.images.append(image_path)
                    self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]
        label = self.labels[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label