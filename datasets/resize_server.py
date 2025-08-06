import os
from PIL import Image

input_folder = "images"
output_folder = "images_resized"
target_size = (518, 518)

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Walk through all subdirectories
for class_name in os.listdir(input_folder):
    class_path = os.path.join(input_folder, class_name)

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):
        input_path = os.path.join(class_path, filename)

        if not os.path.isfile(input_path):
            continue

        try:
            # Construct the new filename
            name, _ = os.path.splitext(filename)
            new_filename = f"{class_name}__{name}.png"
            output_path = os.path.join(output_folder, new_filename)

            # Skip if already exists
            if os.path.exists(output_path):
                print(f"Skipped (already exists): {new_filename}")
                continue

            with Image.open(input_path) as img:
                img = img.convert("RGB")
                img_resized = img.resize(target_size, Image.BILINEAR)
                img_resized.save(output_path)
                print(f"Saved: {new_filename}")
        except Exception as e:
            print(f"Skipped {input_path} due to error: {e}")

