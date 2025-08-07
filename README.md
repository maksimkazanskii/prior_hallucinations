# Prior distribution & Model Confidence


---

## Table of Contents

1. [Overview](#overview)  
2. [Models](#models)  
   - [Classification Models](#classification-models)  
   - [Embedding Models](#embedding-models)  
3. [Quickstart](#quickstart)  
4. [ClickHouse + ChromaDB](#clickhouse--chromadb)  
5. [Embedding Storing (ClickHouse + Chroma)](#embedding-storing-clickhouse--chroma)  
6. [Dataset Preparation](#dataset-preparation)  
7. [Adjusing (Training)](#adjusting-scripts)
8. [Inference & Benchmarking](#inference--benchmarking)  
9. [Utility Scripts](#utility-scripts)  
10. [Config](#config-scripts)
11. [Project Structure](#project-structure)  
12. [License](#license--acknowledgements)  

---

## Overview

This repository provides:

- Classification and embedding models pretrained on ImageNet  
- A ChromaDB vector database (backed by ClickHouse) for storing and querying embeddings  
- End-to-end pipelines for dataset preparation, embedding storage, and inference benchmarking  
- Utility scripts for data inspection and result analysis  

---

## Models

### Classification Models

- `deit_tiny_patch16_224`
- `deit_small_patch16_224`
- `deit_base_patch16_224`
- `resnet50`
- `resnet101`
- `shufflenet_v2_x1_0`

### Embedding Models

- `mobilenet_v2`
- `dinov1_s`
- `dinov1_b`
- `dinov1_b8`
- `dinov2_s`
- `dinov2_b`

---

## Quickstart

1. **Clone the repository**  
   ```bash
   git clone https://github.com/your-org/your-repo.git
   cd your-repo
   ```

2. **Set up a Python environment**  
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   pip install chromadb clickhouse-connect
   ```

---

## ClickHouse + ChromaDB

### Installing ChromaDB

```bash
pip install chromadb
```

### Running the ChromaDB Server

```bash
chroma run --path /absolute/path/to/db --port 8010
```

---

## Embedding Storing (ClickHouse + Chroma)

Scripts under `clickhouse`:

| Script                           | Purpose                                                                                                              |
|----------------------------------|----------------------------------------------------------------------------------------------------------------------|
| `utils/check_collections.py`     | Check all collections and count the number of records in each.                                                       |
| `utils/count_repeated_elements.py` | Count repeated embeddings in each collection.                                                                        |
| `utils/count_unique_embs.py`     | Count unique embeddings in each collection.                                                                           |
| `utils/test_choose.py`           | Test searching the collections.                                                                                       |
| `utils/test_hgs.py`              | Check how hypergraph search (HGS) retrieves images one-by-one.                                                        |
| `process_embeddings.py`          | Process embeddings for each image (for each classification model) and store vectors in ChromaDB.                     |
Run any via:
```bash
python3 clickhouse/utils/<script_name>.py
```

---

## Training (Adjusting)
| Script                           | Purpose                                                                                                             |
|----------------------------------|---------------------------------------------------------------------------------------------------------------------|
| `adjusting/analysis.py`          | Analyzes a pair (classification model + embeddings model), storing values of N and L (number of neighbors within L) |
| `adjusting/analysis_multiple.py` | Same as above but handles multiple model pairs, storing values of N and L                                           |
| `benchmark_performance.py`       | For each image in the training set, computes predicted labels and reports benchmark accuracy                       |
| `find_best_integral.py`          | Processes analysis results, integrates area under the Confidence Curve, and finds the N that maximizes Normalized Confidence Gain |
| `store_best_N.py`                | Filters the main CSV to keep only rows for the best N (highest Normalized Confidence Gain)                          |
| `search_embeddings.py`           | Searches for the 1,000 nearest neighbors (from the ImageNet-1K base set) for each training image embedding         |
| `plot_integrals.py`              | Plots Normalized adjusted integrals for different model pairs across various N                                      |
| `plot_analysis_single.py`        | Plots the Normalized Confidence Gain and the Confidence Curves for a single model pair                             |

## Dataset Preparation

- `datasets/resize_server.py` – Iterate through all images and store resized versions (paths are hardcoded in the file).  
- `datasets/split_train_val.py` – Split the ImageNet-V2 dataset into training/validation sets for further investigation.

Run:
```bash
python3 datasets/resize_server.py
python3 datasets/split_train_val.py
```

---

## Inference & Benchmarking

From the project root:

```bash
python3 -m inference.benchmark_test
```

### Files
| Script                                    | Purpose                                                                                                                      |
|-------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| `benchmark_test.py`                       | Calculate predictions for each image in the internal test set, split into three subsets, and save results to CSV.           |
| `benchmark_test_external.py`              | Same as above for the external test set.                                                                                     |
| `calculate_baseline.py`                   | Calculate the accuracy of models on each subset.                                                                             |
| `calculate_final_integrals.py`            | Calculate the Normalized Confidence Gain for each subset and model/embedding ensemble.                                       |
| `final_inference_combination.py`          | Calculate mean accuracy and coverage for the best N model–embedding pairs (determined on training data).                      |
| `plot_combination_confidence_curves.py`   | Plot confidence curves for each model with embedding ensembles.                                                              |
| `search_embeddings_test.py`               | (Add description as needed.)           
---

## Utility Scripts

Under `utils/`:

| Script               | Purpose                                                                                          |
|----------------------|--------------------------------------------------------------------------------------------------|
| `count_rows.py`      | Calculate the number of rows in a CSV file (filename hardcoded in the script).                  |
| `get_class_names.py` | Get ImageNet-1K class names from the dataset.           
Run:
```bash
python3 utils/count_rows.py
python3 utils/get_class_names.py
```

---
## Config
Under `config/`:
- config.py - the script that contains the names of the folders including the base_dir and other relative paths. 

## Project Structure

```
.
├── clickhouse/
│   ├── __init__.py
│   ├── process_embeddings.py
│   └── utils/
│       ├── check_collections.py
│       ├── count_repeated_elements.py
│       ├── count_unique_embs.py
│       ├── test_choose.py
│       └── test_hgs.py
├── config/
│   ├── __init__.py
│   └── config.py
├── adjusting/
│   ├── __init__.py
│   ├── analysis.py
│   ├── analysis_mulitple.py
│   ├── benchmark_performance.py
│   ├── calculate_final_integrals.py
│   ├── find_best_integral.py
│   ├── plot_analysis_single.py
│   ├── search_embeddings.py
│   ├── store_best_N.py
│   └── plot_intergals.py
├── inference/
│   ├── __init__.py
│   ├── benchmark_test.py
│   ├── benchmark_test_external.py
│   ├── calculate_baseline.py
│   ├── calculate_final_integrals.py
│   ├── final_inference_combination.py
│   ├── plot_combination_confidence_curves.py
│   └── search_embeddings_test.py
├── utils/
│   ├── __init__.py
│   ├── count_rows.py
│   └── get_class_names.py
├── datasets/
│   ├── __init__.py
│   ├── resize_server.py
│   └── split_train_val.py
├── requirements.txt
└── README.md
```

---

## License & Acknowledgements

Licensed under the MIT License.  
