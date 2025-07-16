from datasets import load_dataset

ds = load_dataset("evanarlian/imagenet_1k_resized_256", split="train", streaming=True)

for i, item in enumerate(ds):
    print(f"Label: {item['label']}, Image size: {item['image'].size}")
    item['image'].show()  # opens in Preview (macOS)
    if i == 5:
        break