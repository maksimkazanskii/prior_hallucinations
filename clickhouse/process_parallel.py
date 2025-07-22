import torch
import torch.nn as nn
from torchvision import transforms
from datasets import load_dataset
from tqdm import tqdm
import chromadb
import timm
from itertools import islice
import numpy as np
import multiprocessing as mp
import warnings

warnings.filterwarnings("ignore", message="Mapping deprecated model name")

# --- CONFIG ---
DEVICE = torch.device("cpu")  # <<< CPU inference
BATCH_SIZE = 10
NUM_PROCESSES = mp.cpu_count() - 1  # Leave 1 core free

# MODELS remains unchanged
# COLLECTION_PREFIX, detect_resume_index, get_collection, etc. remain unchanged

# Shared transforms for max size
MAX_SIZE = max([image_size for _, _, image_size in MODELS.values()])
base_transform = transforms.Compose([
    transforms.Resize(MAX_SIZE),
    transforms.CenterCrop(MAX_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- LOAD MODELS TO A GLOBAL DICTIONARY (ONCE) ---
def init_model_worker():
    global models
    models = {}
    for name, (timm_id, _, _) in MODELS.items():
        model = timm.create_model(timm_id, pretrained=True)
        model.eval().to(DEVICE)
        if hasattr(model, 'head'):
            model.reset_classifier(0)
        elif hasattr(model, 'fc'):
            model.fc = nn.Identity()
        models[name] = model

# --- WORKER FUNCTION ---
def run_model(task):
    name, image_np, label, i = task
    from torchvision.transforms.functional import resize, center_crop
    try:
        model = models[name]
        _, _, image_size = MODELS[name]
        image_tensor = torch.from_numpy(image_np).unsqueeze(0)
        image_tensor = resize(image_tensor, [image_size])
        image_tensor = center_crop(image_tensor, image_size).to(DEVICE)

        with torch.no_grad():
            embedding = model(image_tensor).squeeze().cpu().numpy()
            embedding = embedding / np.linalg.norm(embedding)

        return name, i, embedding.tolist(), label
    except Exception as e:
        return name, i, None, f"error: {e}"

# --- INIT: Dataset and buffers ---
dataset = load_dataset("evanarlian/imagenet_1k_resized_256", split="train", streaming=True)
stream = islice(dataset, max_resume_index + 10, None)
batch_buffers = {name: {"ids": [], "embeddings": [], "metadatas": []} for name in MODELS}

# --- MAIN EMBEDDING LOOP ---
with mp.Pool(processes=NUM_PROCESSES, initializer=init_model_worker) as pool:
    for i, row in enumerate(tqdm(stream, desc=f"Processing from {max_resume_index}"), start=max_resume_index):
        try:
            image = base_transform(row["image"])
            image_np = image.numpy()
            label = row["label"]

            tasks = []
            for name in MODELS:
                if i >= resume_indices[name]:
                    tasks.append((name, image_np, label, i))

            results = pool.map(run_model, tasks)

            for name, image_id, embedding, label_or_err in results:
                if embedding is None:
                    tqdm.write(f"⚠️ Model {name}, image {image_id}: {label_or_err}")
                    continue

                buf = batch_buffers[name]
                buf["ids"].append(f"{name}_{image_id}")
                buf["embeddings"].append(embedding)
                buf["metadatas"].append({
                    "model": name,
                    "image_id": image_id,
                    "label": label_or_err
                })

                if len(buf["ids"]) >= BATCH_SIZE:
                    get_collection(name).add(**buf)
                    batch_buffers[name] = {"ids": [], "embeddings": [], "metadatas": []}

            tqdm.write(f"✅ Finished image {i} for all models")

        except Exception as e:
            tqdm.write(f"⚠️ Error at image {i}: {e}")

        if IMAGE_LIMIT and i >= IMAGE_LIMIT:
            break

# --- FINAL FLUSH ---
print("🧹 Flushing remaining batches...")
for name, buf in batch_buffers.items():
    if buf["ids"]:
        get_collection(name).add(**buf)

print("\n✅ All embeddings saved.")
