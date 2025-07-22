import torch
import torch.nn as nn
from torchvision import transforms
from datasets import load_dataset
from tqdm import tqdm
import chromadb
import timm
import warnings

warnings.filterwarnings("ignore", message="Mapping deprecated model name")

# --- CONFIGURATION ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MODEL_NAME = "dinov1_s"
TIMM_ID = "vit_small_patch16_224_dino"
IMAGE_SIZE = 224
COLLECTION_NAME = f"imagenet_emb_cosine_{MODEL_NAME}"

# --- Connect to ChromaDB ---
print("🔌 Connecting to Chroma HTTP server (ClickHouse backend)...")
client = chromadb.HttpClient(host="localhost", port=8010)
collection = client.get_or_create_collection(name=COLLECTION_NAME)
print(f"✅ Connected to collection: {COLLECTION_NAME}")

# --- Load model (required only if verifying content; here it's unused) ---
model = timm.create_model(TIMM_ID, pretrained=True)
model.eval().to(DEVICE)
if hasattr(model, 'head'):
    model.reset_classifier(0)
elif hasattr(model, 'fc'):
    model.fc = nn.Identity()

# --- Dataset ---
print("🌐 Connecting to ImageNet streaming dataset...")


# --- Reload stream and check embeddings ---
dataset = load_dataset("evanarlian/imagenet_1k_resized_256", split="train", streaming=True)

print("🔍 Starting verification...")
missing_count = 0

for i, row in enumerate(tqdm(dataset, total=12000000, desc="🔎 Verifying images")):
    try:
        results = collection.get(
            where={"image_id": i},
            include=["metadatas"]
        )
        if not results["metadatas"]:
            print(f"❌ Missing embedding for image_id {i}")
            missing_count += 1
    except Exception as e:
        print(f"⚠️ Error checking image_id {i}: {e}")

print(f"\n✅ Verification completed. Total missing images: {missing_count}")
