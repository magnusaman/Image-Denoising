import os
import re
import shutil
from sklearn.model_selection import train_test_split

# Paths
BASE_DIR = "dataset/tid2013"
ALL_IMAGES_DIR = os.path.join(BASE_DIR, "all_images")
REFERENCE_DIR = os.path.join(BASE_DIR, "reference_images")
DISTORTED_DIR = os.path.join(BASE_DIR, "distorted_images")

# Step 1: Combine all images in a single folder
os.makedirs(ALL_IMAGES_DIR, exist_ok=True)

# Copy clean images
for file in os.listdir(REFERENCE_DIR):
    src = os.path.join(REFERENCE_DIR, file)
    dst = os.path.join(ALL_IMAGES_DIR, file)
    shutil.copy(src, dst)

# Copy noisy images
for file in os.listdir(DISTORTED_DIR):
    src = os.path.join(DISTORTED_DIR, file)
    dst = os.path.join(ALL_IMAGES_DIR, file)
    shutil.copy(src, dst)

print(f"All images consolidated in {ALL_IMAGES_DIR}")

# Step 2: Create labels
image_labels = []
files = os.listdir(ALL_IMAGES_DIR)
for file in files:
    if re.match(r"i\d{2}\.bmp", file):
        label = "clean"
    elif re.match(r"i\d{2}_\d{2}_\d\.bmp", file):
        distortion_type = re.search(r"_(\d{2})_", file).group(1)
        label = f"distortion_{distortion_type}"
    else:
        continue
    image_labels.append((file, label))

print(f"Total images labeled: {len(image_labels)}")

# Step 3: Split into train, val, test
train, test = train_test_split(image_labels, test_size=0.2, random_state=42)
train, val = train_test_split(train, test_size=0.1, random_state=42)

# Step 4: Save splits
def save_split(data, split_name):
    split_dir = os.path.join(BASE_DIR, split_name)
    os.makedirs(split_dir, exist_ok=True)
    for file, label in data:
        src = os.path.join(ALL_IMAGES_DIR, file)
        dst_dir = os.path.join(split_dir, label)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dst_dir, file))

save_split(train, "train")
save_split(val, "val")
save_split(test, "test")

print("Dataset split completed!")
