import os
import torch
import timm
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Define models and config
MODELS = {
    "dinov1_s": ("vit_small_patch16_224_dino", 384, 224),
    "dinov1_b": ("vit_base_patch16_224_dino", 768, 224),
    "dinov1_b8": ("vit_base_patch8_224_dino", 768, 224),
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, 518),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, 518),
    "mobilenet_v2": ("mobilenetv2_100", 960, 224),
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_FOLDER = "imagenet-a"  # path to ImageNet-A dataset
OUTPUT_DIR = "embeddings"    # directory to save outputs
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Image loader
def load_image(path, image_size):
    img = Image.open(path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])
    return transform(img).unsqueeze(0)

# Get all image paths
def get_image_paths(folder):
    image_paths = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(root, file))
    return image_paths

# Main embedding loop
def compute_embeddings(model_name, timm_id, dim, image_size, image_paths):
    print(f"Processing: {model_name}...")
    model = timm.create_model(timm_id, pretrained=True)
    model.eval().to(DEVICE)

    embeddings = []
    image_ids = []

    with torch.no_grad():
        for path in tqdm(image_paths):
            try:
                img = load_image(path, image_size).to(DEVICE)
                output = model.forward_features(img)
                output = output.mean(dim=1) if output.ndim == 3 else output
                embeddings.append(output.squeeze(0).cpu().numpy())
                image_ids.append(os.path.relpath(path, IMAGE_FOLDER))
            except Exception as e:
                print(f"Failed on {path}: {e}")

    embeddings = np.stack(embeddings)
    np.savez_compressed(os.path.join(OUTPUT_DIR, f"{model_name}_embeddings.npz"),
                        image_ids=image_ids, embeddings=embeddings)
    print(f"Saved: {model_name}_embeddings.npz")

# Run for all models
def main():
    image_paths = get_image_paths(IMAGE_FOLDER)
    print(f"Found {len(image_paths)} images.")

    for name, (timm_id, dim, image_size) in MODELS.items():
        compute_embeddings(name, timm_id, dim, image_size, image_paths)

if __name__ == "__main__":
    main()