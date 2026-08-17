from pathlib import Path
from PIL import Image

# -----------------------------------
# Dataset path
# -----------------------------------

DATA_DIR = Path("Raw_data/bottle")

TRAIN_GOOD = DATA_DIR / "train" / "good"

# -----------------------------------
# Find images
# -----------------------------------

images = list(TRAIN_GOOD.glob("*.png"))

print("Number of training images:", len(images))

# -----------------------------------
# Inspect first image
# -----------------------------------

image_path = images[0]

image = Image.open(image_path)

print("Image path:", image_path)
print("Image mode:", image.mode)
print("Image size:", image.size)
print("Image format:", image.format)

# -----------------------------------
# Inspect pixel information
# -----------------------------------

print("Image data type:", image.getbands())

# -----------------------------------
# Test images
# -----------------------------------

TEST_DIR = DATA_DIR / "test"

for folder in TEST_DIR.iterdir():

    if folder.is_dir():

        count = len(list(folder.glob("*.png")))

        print(f"{folder.name}: {count} images")