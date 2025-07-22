import os
import shutil
import random
from collections import defaultdict

# Input: path to the top-level ImageNet-A folder
DATASET_PATH = '/Users/maksimkazanskii2/Desktop/priora_data/imagenet-a'
OUTPUT_PATH = '/Users/maksimkazanskii2/Desktop/priora_data/imagenet-a-split'
VAL_DIR = os.path.join(OUTPUT_PATH, 'validation')
TEST_DIR = os.path.join(OUTPUT_PATH, 'test')

random.seed(42)

# Extract true class from filename
def extract_class_from_filename(filename):
    parts = filename.split('_')
    return parts[1].strip().lower() if len(parts) > 1 else 'unknown'

# Collect all images and their true classes
class_to_images = defaultdict(list)

for subdir in os.listdir(DATASET_PATH):
    full_subdir = os.path.join(DATASET_PATH, subdir)
    if not os.path.isdir(full_subdir):
        continue

    for filename in os.listdir(full_subdir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            true_class = extract_class_from_filename(filename)
            full_path = os.path.join(full_subdir, filename)
            class_to_images[true_class].append(full_path)

# Get list of unique classes and split
all_classes = list(class_to_images.keys())
random.shuffle(all_classes)

split_idx = int(0.75 * len(all_classes))
val_classes = all_classes[:split_idx]
test_classes = all_classes[split_idx:]

# Helper to copy images
def copy_images(class_list, target_root):
    for cls in class_list:
        dst_cls_dir = os.path.join(target_root, cls)
        os.makedirs(dst_cls_dir, exist_ok=True)
        for img_path in class_to_images[cls]:
            shutil.copy2(img_path, os.path.join(dst_cls_dir, os.path.basename(img_path)))

# Perform copy
copy_images(val_classes, VAL_DIR)
copy_images(test_classes, TEST_DIR)

# Report
print(f"✅ Split complete.")
print(f"Validation: {len(val_classes)} classes")
print(f"Test: {len(test_classes)} classes")
