import os
import shutil
import random
from tqdm import tqdm
import json
from config.config import IMAGENET_DIR
# Load config
with open("config/config.json", "r") as f:
    config = json.load(f)

# Define directories
image_net_dir = IMAGENET_DIR
source_dir = os.path.join(image_net_dir, "/imagenetv2-matched-frequency-format-val")
output_dir = os.path.join(image_net_dir, "/split_data")
train_dir = os.path.join(output_dir, "train")
val_dir = os.path.join(output_dir, "val")

# Clean existing train/val folders if they exist
for folder in [train_dir, val_dir]:
    if os.path.exists(folder):
        shutil.rmtree(folder)

# Create output dirs
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# Get list of all class folders
all_classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
random.shuffle(all_classes)

# Split classes into 75% train and 25% val
split_idx = int(0.75 * len(all_classes))
train_classes = all_classes[:split_idx]
val_classes = all_classes[split_idx:]

# Copy files
def copy_class_images(class_list, target_dir):
    for class_name in tqdm(class_list, desc=f"Copying to {os.path.basename(target_dir)}"):
        class_path = os.path.join(source_dir, class_name)
        for fname in os.listdir(class_path):
            src = os.path.join(class_path, fname)
            dst_name = f"{class_name}_{fname}"
            dst = os.path.join(target_dir, dst_name)
            shutil.copy2(src, dst)

copy_class_images(train_classes, train_dir)
copy_class_images(val_classes, val_dir)
