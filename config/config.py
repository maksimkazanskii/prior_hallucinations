from pathlib import Path

# Base directory for all data
BASE_DIR = Path("/Users/maksimkazanskii2/Desktop/prior_data")

DATASET_TEST_EXTERNAL = BASE_DIR / "objectNet/images_resized"

OBJECTNET_TO_IMAGENET = BASE_DIR / "classes/mappings/folder_to_objectnet_label.json"
CLASS_DIR_IMAGENET = BASE_DIR / "classes/mappings/imagenet_labels.json"
IMAGE_ID_WHITELIST = BASE_DIR / "predictions_test/external_data/clean_ids.csv"

INPUT_RESULTS_TEST = BASE_DIR / "results_test_external/coverage_accuracy_best_N"
RESULTS_TEST_INTERNAL = BASE_DIR / "results_test_internal"
RESULTS_TEST_EXTERNAL = BASE_DIR / "results_test_external"
RESULTS_TRAIN = BASE_DIR / "results"

PREDICTIONS_TEST_INTERNAL = BASE_DIR / "predictions_test/internal"
PREDICTIONS_TEST_EXTERNAL = BASE_DIR / "predictions_test/external_data"

DISTANCES_TEST_INTERNAL = BASE_DIR / "distances_test/internal"
DISTANCES_TEST_EXTERNAL = BASE_DIR / "distances_test/external"
