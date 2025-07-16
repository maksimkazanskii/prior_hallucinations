import chromadb

# Path to your ChromaDB folder on Desktop
PERSIST_DIR = "/Users/maksimkazanskii2/Desktop/priora_db"
COLLECTION_PREFIX = "imagenet_embeddings"

# List of models used
MODEL_NAMES = ["dinov1_s", "dinov2_s", "dinov2_b"]

# Connect to ChromaDB
client = chromadb.PersistentClient(path=PERSIST_DIR)

print(f"🔍 Scanning collections in: {PERSIST_DIR}")
for model_name in MODEL_NAMES:
    collection_name = f"{COLLECTION_PREFIX}_{model_name}"
    try:
        collection = client.get_collection(collection_name)
        results = collection.get(limit=1_000_000, include=[])
        count = len(results["ids"])
        print(f"📊 Collection '{collection_name}': {count} records")
    except Exception as e:
        print(f"⚠️ Error accessing collection '{collection_name}': {e}")