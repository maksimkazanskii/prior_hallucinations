import chromadb

# --- CONFIGURATION ---
BACKUP_PATH = "/Users/maksimkazanskii2/Desktop/priora_db_backup"
NEW_PATH = "/Users/maksimkazanskii2/Desktop/priora_db"
COLLECTION_PREFIX = "imagenet_embeddings"

# --- MODELS: name -> (timm_id, embedding_dim, image_input_size)
MODELS = {
    "dinov1_s": ("vit_small_patch16_224_dino", 384, 224),
    "dinov1_b": ("vit_base_patch16_224_dino", 768, 224),
    "dinov1_b8": ("vit_base_patch8_224_dino", 768, 224),
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 384, 518),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 768, 518),
    "mobilenet_v2": ("mobilenetv2_100", 960, 224),
}

print("🔄 Restoring ChromaDB collections from backup...")

# Setup clients
backup_client = chromadb.PersistentClient(path=BACKUP_PATH)
new_client = chromadb.PersistentClient(path=NEW_PATH)

for model_name in MODELS:
    print(f"\n📦 Restoring collection: {model_name}")
    collection_name = f"{COLLECTION_PREFIX}_{model_name}"
    try:
        old_collection = backup_client.get_collection(collection_name)
        new_collection = new_client.get_or_create_collection(collection_name)
        results = old_collection.get(limit=1_000_000, include=["embeddings", "metadatas"])
        ids = results["ids"]
        embeddings = results["embeddings"]
        metadatas = results["metadatas"]

        print(f"🧠 {len(ids)} embeddings found. Inserting into new collection...")

        # Insert in chunks if necessary
        CHUNK_SIZE = 1000
        for i in range(0, len(ids), CHUNK_SIZE):
            print(i*1000)
            new_collection.add(
                ids=ids[i:i + CHUNK_SIZE],
                embeddings=embeddings[i:i + CHUNK_SIZE],
                metadatas=metadatas[i:i + CHUNK_SIZE]
            )

        print(f"✅ Successfully restored {len(ids)} entries to {collection_name}")

    except Exception as e:
        print(f"⚠️ Failed to restore {model_name}: {e}")

print("\n🎉 All available collections have been restored.")