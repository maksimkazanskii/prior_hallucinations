import torch
import torch.nn as nn
from torchvision import transforms
from datasets import load_dataset
from tqdm import tqdm
import chromadb
import timm
from itertools import islice
import warnings

warnings.filterwarnings("ignore", message="Mapping deprecated model name")

# --- CONFIGURATION ---
PERSIST_DIR = "/Users/maksimkazanskii2/Desktop/priora_db"
COLLECTION_PREFIX = "imagenet_embeddings"
IMAGE_LIMIT = None  # Set to e.g. 1000 for testing
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DETECT_CHUNK_SIZE = 10000  # Chunk size for safe resume index detection

# --- MODELS: name -> (timm_id, embedding_dim, image_input_size)
MODELS = {
    "dinov1_s": ("vit_small_patch16_224_dino", 384, 224),
    "dinov1_b": ("vit_base_patch16_224_dino", 768, 224),
    "dinov1_b8": ("vit_base_patch8_224_dino", 768, 224),
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, 518),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, 518),
    "mobilenet_v2": ("mobilenetv2_100", 960, 224),
}

# --- SETUP CHROMADB CLIENT ---
print("🔌 Connecting to ChromaDB ...")
import os
print("  📁 DB exists:", os.path.exists(PERSIST_DIR))
print("  📁 Contents:", os.listdir(PERSIST_DIR))
client = chromadb.PersistentClient(path=PERSIST_DIR)
print("✅ Chroma client connected.")
def get_collection(model_name):
    return client.get_or_create_collection(name=f"{COLLECTION_PREFIX}_{model_name}")

# --- SAFE RESUME INDEX DETECTION (CHUNKED) ---
def detect_resume_index(model_name):
    collection = get_collection(model_name)
    max_id = -1
    offset = 0
    try:
        while True:
            results = collection.get(limit=DETECT_CHUNK_SIZE, offset=offset, include=["metadatas"])
            if not results["metadatas"]:
                break
            ids = [m["image_id"] for m in results["metadatas"] if "image_id" in m]
            if ids:
                max_id = max(max_id, max(ids))
            offset += DETECT_CHUNK_SIZE
            print(offset)
    except Exception as e:
        print(f"⚠️ Error detecting resume index for {model_name}: {e}")
    return max_id + 1

print("🔍 Detecting resume index per model ...")
resume_indices = {name: detect_resume_index(name) for name in MODELS}
print("📌 Resume indices:", resume_indices)

# --- IMAGE TRANSFORM FACTORY ---
def get_transform(image_size):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

# --- LOAD MODELS ---
def load_model(timm_id):
    print("🔄 Loading model:", timm_id)
    model = timm.create_model(timm_id, pretrained=True)
    model.eval().to(DEVICE)
    if hasattr(model, 'head'):
        model.reset_classifier(0)
    elif hasattr(model, 'fc'):
        model.fc = nn.Identity()
    return model

models = {name: load_model(timm_id) for name, (timm_id, _, _) in MODELS.items()}

# --- LOAD DATASET (STREAMING) ---
print("🌐 Connecting to dataset ...")
dataset = load_dataset("evanarlian/imagenet_1k_resized_256", split="train", streaming=True)
max_resume_index = max(resume_indices.values())
stream = islice(dataset, max_resume_index, None)

# --- EMBEDDING LOOP ---
for i, row in enumerate(tqdm(stream, desc=f"Processing from {max_resume_index}"), start=max_resume_index):
    try:
        for name, (timm_id, dim, image_size) in MODELS.items():
            if i < resume_indices[name]:
                continue  # Skip already processed

            transform = get_transform(image_size)
            image = transform(row["image"]).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                embedding = models[name](image).squeeze().cpu().tolist()

            collection = get_collection(name)
            collection.add(
                ids=[f"{name}_{i}"],
                embeddings=[embedding],
                metadatas=[{
                    "model": name,
                    "image_id": i,
                    "label": row["label"]
                }]
            )

        tqdm.write(f"✅ Finished image {i} for all models")
    except Exception as e:
        tqdm.write(f"⚠️ Error at image {i}: {e}")

    if IMAGE_LIMIT and i >= IMAGE_LIMIT:
        break

print(f"\n✅ All embeddings saved to ChromaDB in: {PERSIST_DIR}")
