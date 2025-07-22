import torch
import torch.nn as nn
from torchvision import transforms
from datasets import load_dataset
from tqdm import tqdm
import chromadb
import timm
from itertools import islice
import warnings
import numpy as np
from collections import deque

warnings.filterwarnings("ignore", message="Mapping deprecated model name")

# --- CONFIGURATION ---
COLLECTION_PREFIX = "imagenet_emb_cosine"
IMAGE_LIMIT = None  # Set to e.g. 1000 for testing
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE = 20
DETECT_CHUNK_SIZE = 10000

# --- MODELS: name -> (timm_id, embedding_dim, image_input_size)
MODELS = {
    "dinov1_s": ("vit_small_patch16_224_dino", 384, 224),
    "dinov1_b": ("vit_base_patch16_224_dino", 768, 224),
    "dinov1_b8": ("vit_base_patch8_224_dino", 768, 224),
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, 518),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, 518),
    "mobilenet_v2": ("mobilenetv2_100", 960, 224),
}

# --- CONNECT TO CHROMADB SERVER ---
print("🔌 Connecting to Chroma HTTP server (ClickHouse backend)...")
client = chromadb.HttpClient(host="localhost", port=8010)
print("✅ Connected")

def get_collection(model_name):
    return client.get_or_create_collection(name=f"{COLLECTION_PREFIX}_{model_name}")

# --- RESUME INDEX DETECTION ---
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
            print(f"📦 {model_name}: checked {offset} entries")
    except Exception as e:
        print(f"⚠️ Error detecting resume index for {model_name}: {e}")
    return max_id + 1

print("🔍 Detecting resume index per model ...")
resume_indices = {name: detect_resume_index(name) for name in MODELS}
max_resume_index = max(resume_indices.values())
print("📌 Resume indices:", resume_indices)
print(f"⏭️ Will resume streaming from index: {max_resume_index}")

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
stream = islice(dataset, max_resume_index, None)

# --- MAIN BATCH PROCESSING LOOP ---
image_buffer = deque()
index = max_resume_index

for row in tqdm(stream, desc="🔄 Processing images"):
    image_buffer.append((index, row))
    index += 1

    if len(image_buffer) < BATCH_SIZE:
        continue

    for model_name, (timm_id, dim, image_size) in MODELS.items():
        if image_buffer[0][0] < resume_indices[model_name]:
            continue

        transform = get_transform(image_size)
        images, ids, metadatas = [], [], []

        for i, item in image_buffer:
            if i < resume_indices[model_name]:
                continue
            try:
                img_tensor = transform(item["image"])
                images.append(img_tensor)
                ids.append(f"{model_name}_{i}")
                metadatas.append({
                    "model": model_name,
                    "image_id": i,
                    "label": item["label"]
                })
            except Exception as e:
                tqdm.write(f"⚠️ Transform error at index {i}: {e}")

        if not images:
            continue

        try:
            batch_tensor = torch.stack(images).to(DEVICE)
            with torch.no_grad():
                emb = models[model_name](batch_tensor).cpu().numpy()
                emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
                get_collection(model_name).add(
                    ids=ids,
                    embeddings=emb.tolist(),
                    metadatas=metadatas
                )
            tqdm.write(f"✅ {model_name}: Saved batch ending at image {image_buffer[-1][0]}")
        except Exception as e:
            tqdm.write(f"❌ Error inferring/saving batch for {model_name}: {e}")

    image_buffer.clear()

    if IMAGE_LIMIT and index >= IMAGE_LIMIT:
        break

# --- FLUSH REMAINING ---
print("🧹 Flushing remaining images...")
if image_buffer:
    for model_name, (timm_id, dim, image_size) in MODELS.items():
        transform = get_transform(image_size)
        images, ids, metadatas = [], [], []

        for i, item in image_buffer:
            if i < resume_indices[model_name]:
                continue
            try:
                img_tensor = transform(item["image"])
                images.append(img_tensor)
                ids.append(f"{model_name}_{i}")
                metadatas.append({
                    "model": model_name,
                    "image_id": i,
                    "label": item["label"]
                })
            except Exception as e:
                tqdm.write(f"⚠️ Transform error at index {i}: {e}")

        if not images:
            continue

        try:
            batch_tensor = torch.stack(images).to(DEVICE)
            with torch.no_grad():
                emb = models[model_name](batch_tensor).cpu().numpy()
                emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
                get_collection(model_name).add(
                    ids=ids,
                    embeddings=emb.tolist(),
                    metadatas=metadatas
                )
            tqdm.write(f"✅ {model_name}: Flushed final batch ending at {image_buffer[-1][0]}")
        except Exception as e:
            tqdm.write(f"❌ Error flushing final batch for {model_name}: {e}")

print("\n✅ All embeddings saved to ChromaDB.")
