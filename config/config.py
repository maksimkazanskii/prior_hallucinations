from pathlib import Path

# Base directory for all data

BASE_DIR = Path("/Users/maksimkazanskii2/Desktop/priora_data_exp")

COLLECTION_PREFIX = "imagenet_emb_cosine"

DATASET_TEST_EXTERNAL = BASE_DIR / "objectNet/images_resized"
DATASET_TEST_INTERNAL = BASE_DIR /"imageNetV2/split_data/val"

IMAGENET_DIR = BASE_DIR / "imageNetV2"
IMAGENET_DATA_DIR = BASE_DIR / "imageNetV2/data"
OBJECTNET_TO_IMAGENET = BASE_DIR / "objectNet/classes/mappings/folder_to_objectnet_label.json"
CLASS_DIR_IMAGENET = BASE_DIR / "objectNet/classes/mappings/imagenet_labels.json"
IMAGE_ID_WHITELIST = BASE_DIR / "objectNet/predictions_test/external_data/clean_ids.csv"

INPUT_RESULTS_TEST = BASE_DIR / "results_test_external/coverage_accuracy_best_N"
RESULTS_TEST_INTERNAL = BASE_DIR / "results_test_internal"
RESULTS_TEST_EXTERNAL = BASE_DIR / "results_test_external"
RESULTS_TRAIN = BASE_DIR / "results"

PREDICTIONS_TEST_INTERNAL = BASE_DIR / "predictions_test/internal_test"
PREDICTIONS_TEST_EXTERNAL = BASE_DIR / "predictions_test/external_data"
PREDICTIONS_TRAIN  = BASE_DIR / "predictions"

DISTANCES_TEST_INTERNAL = BASE_DIR / "distances_test/internal"
DISTANCES_TEST_EXTERNAL = BASE_DIR / "distances_test/external"

DISTANCES_TRAIN = BASE_DIR /"distances"

COMBINATION_EXTERNAL_TEST = RESULTS_TRAIN / "combination_external_test"
COMBINATION_INTERNAL_TEST = RESULTS_TRAIN / "combination_internal_test"