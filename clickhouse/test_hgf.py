from datasets import load_dataset
from itertools import islice

dataset = load_dataset("evanarlian/imagenet_1k_resized_256", split="train", streaming=True)

for i, row in enumerate(islice(dataset, 0, 190)):
    print(f"{i+190290}: ✅ Got row: label={row['label']}")