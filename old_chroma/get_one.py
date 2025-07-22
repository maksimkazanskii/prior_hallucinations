from chromadb import PersistentClient

client = PersistentClient(path="/Users/maksimkazanskii2/Desktop/priora_db")

collection = client.get_collection(name="vit_small_patch14_dinov2.lvd142m")

print("🧪 Trying to get 1 record (no metadata)...")
result = collection.get(limit=1, include=[])

print("✅ Got result:", result)