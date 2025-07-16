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

# --- MODELS: name -> (timm_id, embedding_dim, image_input_size)
MODELS = {
    "dinov1_s": ("vit_small_patch16_224_dino", 384, 224),
    "dinov1_b": ("vit_base_patch16_224_dino", 768, 224),
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, 518),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, 518),
    "mobilenet_v2": ("mobilenetv2_100", 960, 224),
}


# --- SETUP CHROMADB CLIENT ---

client = chromadb.PersistentClient(path=PERSIST_DIR)

def get_collection(model_name):
    return client.get_or_create_collection(name=f"{COLLECTION_PREFIX}_{model_name}")

# --- DETECT RESUME INDEX PER MODEL ---

def detect_resume_index(model_name):
    collection = get_collection(model_name)
    try:
        results = collection.get(limit=1_000_000, include=["metadatas"])
        ids = [m["image_id"] for m in results["metadatas"] if "image_id" in m]
        return max(ids) + 1 if ids else 0
    except:
        return 0

resume_indices = {name: detect_resume_index(name) for name in MODELS}
print("🔄 Resume indices per model:", resume_indices)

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
    print("loading model", timm_id)
    model = timm.create_model(timm_id, pretrained=True)
    model.eval().to(DEVICE)
    if hasattr(model, 'head'):
        model.reset_classifier(0)
    elif hasattr(model, 'fc'):
        model.fc = nn.Identity()
    return model

models = {name: load_model(timm_id) for name, (timm_id, _, _) in MODELS.items()}

# --- LOAD DATASET (STREAMING) ---

dataset = load_dataset("evanarlian/imagenet_1k_resized_256", split="train", streaming=True)
max_resume_index = max(resume_indices.values())
stream = islice(dataset, max_resume_index, None)

# --- EMBEDDING LOOP ---

for i, row in enumerate(tqdm(stream, desc=f"Processing from {max_resume_index}"), start=max_resume_index):
    try:
        for name, (timm_id, dim, image_size) in MODELS.items():
            if i < resume_indices[name]:
                continue  # Already processed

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

print(f"✅ All embeddings saved to ChromaDB in: {PERSIST_DIR}")
