# Land Use Classification Pipeline

A complete machine learning pipeline for land use / land cover (LULC) classification using Sentinel-2 satellite imagery and point training samples. Produces georeferenced classification maps using three independent classifiers: CNN, KNN, and SVM.

---

## Table of Contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Input Files](#input-files)
5. [How to Run](#how-to-run)
6. [Configuration](#configuration)
7. [Pipeline Architecture](#pipeline-architecture)
8. [Classifiers](#classifiers)
9. [Output Files](#output-files)
10. [Class Legend & Colors](#class-legend--colors)
11. [Accuracy & Validation](#accuracy--validation)
12. [GPU Support](#gpu-support)
13. [Improving Accuracy](#improving-accuracy)
14. [Known Limitations](#known-limitations)

---

## Overview

The pipeline takes:
- A **multi-band Sentinel-2 GeoTIFF** as the input image
- A **point shapefile** with labeled training samples (field: `Classes`)

It automatically:
1. Loads and normalises the raster
2. Computes spectral indices (NDVI, NDWI, NDBI) and appends them as extra bands
3. Extracts training patches and pixel values at each labeled point
4. Runs 5-fold cross-validation for each classifier and reports accuracy
5. Trains final models on all data
6. Performs full-image inference for all three classifiers
7. Saves three output GeoTIFFs with embedded colormaps

---

## Requirements

| Package | Purpose |
|---------|---------|
| `rasterio` | GeoTIFF reading/writing |
| `numpy` | Array operations |
| `geopandas` | Shapefile loading and CRS reprojection |
| `torch` (PyTorch) | CNN model training and inference |
| `scikit-learn` | KNN, SVM, cross-validation, metrics |
| `shapely` | Geometry support |
| `fiona` | Shapefile backend for geopandas |
| `pyproj` | Coordinate reference system transformations |

---

## Installation

### 1. Install dependencies

```bash
pip install rasterio numpy geopandas scikit-learn shapely fiona pyproj
```

### 2. Install PyTorch

**CPU only (default):**
```bash
pip install torch
```

**With NVIDIA GPU support (recommended for faster inference):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

> If the download times out (file is ~2.4 GB), download the `.whl` file manually in your browser from `https://download.pytorch.org/whl/cu121/` and install with:
> ```bash
> pip install path\to\torch-*.whl --force-reinstall --no-deps
> ```

### 3. Verify GPU detection (optional)

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

---

## Input Files

Place both files in the **same folder as `classify.py`**:

### `tif - Band_11.tif`
- Multi-band Sentinel-2 GeoTIFF
- Expected band order: **B2, B3, B4, B8, B11, B12** (Blue, Green, Red, NIR, SWIR1, SWIR2)
- NoData fill value: `-3.4×10³⁸` (standard Sentinel-2 fill)
- Any CRS is supported (the shapefile is reprojected to match automatically)

### `Training_Samples.shp`
- Point shapefile with one point per training sample
- Must contain a column named **`Classes`** with the land cover class name as a string
- Any CRS is supported (reprojected to raster CRS automatically)
- Points that fall outside the raster extent or on NoData pixels are automatically skipped

---

## How to Run

```bash
cd path\to\your\folder
python classify.py
```

The script prints progress to the terminal for every step. Full-image inference over a large raster (e.g. 9893×9506 px) takes several minutes even with GPU.

---

## Configuration

All tunable parameters are at the top of `classify.py`:

```python
RASTER_PATH = "tif - Band_11.tif"   # input raster filename
SHAPE_PATH  = "Training_Samples.shp" # input shapefile filename

PATCH_SIZE  = 21      # CNN spatial context window (pixels, must be odd)
CNN_EPOCHS  = 60      # number of training epochs for the CNN
CNN_BATCH   = 64      # mini-batch size during CNN training
KNN_K       = 3       # number of neighbours for KNN
CV_FOLDS    = 5       # number of cross-validation folds
AUG_MIN     = 15      # minimum samples per class per fold (rare classes are augmented up to this)

# Spectral band indices (0-based) — adjust if your band order differs
IDX_RED   = 2   # Red band (B4)
IDX_NIR   = 3   # NIR band (B8)
IDX_GREEN = 1   # Green band (B3)
IDX_SWIR  = 4   # SWIR1 band (B11) — set to None if not available
```

---

## Pipeline Architecture

```
tif - Band_11.tif          Training_Samples.shp
        │                           │
        ▼                           ▼
  Load raster               Load shapefile
  (H × W × 6 bands)         Reproject to raster CRS
        │                           │
        ▼                           │
  Normalise bands [0,1]             │
        │                           │
        ▼                           │
  Compute spectral indices          │
  NDVI / NDWI / NDBI                │
  → 9 total bands                   │
        │                           ▼
        │                   Extract pixel values
        │                   at training points (N × 9)
        │                           │
        ├───────────────────────────┤
        │                           │
        ▼                           ▼
  Extract 21×21 patches       Pixel-level features
  (N × 9 × 21 × 21)           (N × 9)
        │                           │
        ▼                     ┌─────┴─────┐
     [ CNN ]               [ KNN ]     [ SVM ]
        │                     │           │
        ▼                     ▼           ▼
  Full-image inference   Full-image   Full-image
  (sliding window)       inference    inference
        │                     │           │
        ▼                     ▼           ▼
classification_cnn.tif  classification_knn.tif  classification_svm.tif
```

---

## Classifiers

### CNN (Convolutional Neural Network)

Uses **spatial context** — a 21×21 pixel patch centred on each pixel is fed into the network. This allows the CNN to use texture and neighbourhood patterns, not just the pixel's own value.

**Architecture:**
```
Input: (N, 9, 21, 21)
  Conv2d(9→32, k=3) → BatchNorm → ReLU
  Conv2d(32→32, k=3) → BatchNorm → ReLU
  MaxPool2d(2)
  Conv2d(32→64, k=3, pad=1) → BatchNorm → ReLU
  Flatten → Linear(1600→128) → Dropout(0.3) → ReLU
  Linear(128 → num_classes)
```

**Training details:**
- Loss: **Focal Loss** (γ=2) — focuses training on hard, misclassified examples
- Optimiser: Adam (lr=1e-3)
- Scheduler: Cosine Annealing LR — smoothly decays learning rate over epochs
- Augmentation: flip (H/V), rotate (90°/180°/270°), Gaussian noise — rare classes augmented to `AUG_MIN` samples per fold

**Inference:** sliding-window row-by-row using `numpy.lib.stride_tricks` for zero-copy patch extraction. Runs on GPU when available.

---

### KNN (K-Nearest Neighbours)

Uses **per-pixel spectral values only** (no spatial context). For each pixel, finds the K=3 most spectrally similar training points and assigns the majority class.

- Features: 9 normalised band values (6 raw bands + NDVI + NDWI + NDBI)
- Rare classes oversampled per fold with small Gaussian noise
- Inference: batched prediction over the full flattened image

---

### SVM (Support Vector Machine)

Uses **per-pixel spectral values** with an RBF (Radial Basis Function) kernel. SVM finds the maximum-margin decision boundary between classes, making it robust on small datasets.

- Features: 9 StandardScaler-normalised values (SVM requires zero-mean unit-variance)
- `C=10`, `gamma='scale'`, `class_weight='balanced'`
- The scaler is fitted inside each CV fold only (no data leakage)
- Rare classes oversampled per fold

---

## Output Files

| File | Classifier | Description |
|------|-----------|-------------|
| `classification_cnn.tif` | CNN | Spatial-context patch-based classification |
| `classification_knn.tif` | KNN | Nearest-neighbour spectral classification |
| `classification_svm.tif` | SVM | Maximum-margin spectral classification |

All outputs:
- Single-band `uint8` GeoTIFF
- Same CRS, extent, and resolution as the input raster
- NoData value: `255`
- Embedded colormap (readable by QGIS and ArcGIS)
- Class values: `0–9` matching the legend below

### Opening in QGIS
1. Drag and drop the `.tif` file into QGIS
2. The colormap is automatically applied — each class shows a distinct colour
3. Use **Layer Properties → Symbology** to customise colours or add labels

---

## Class Legend & Colors

| Code | Class Name | Color |
|------|-----------|-------|
| 0 | Cultures d'été | Yellow |
| 1 | Cultures pluviales | Light green |
| 2 | Cultures pérennes | Forest green |
| 3 | Forêt | Dark green |
| 4 | Habitat | Red |
| 5 | Jachère | Tan |
| 6 | Maquis et garrigue | Olive |
| 7 | Oliviers | Yellow-green |
| 8 | Plan d'eau permanent | Blue |
| 9 | Steppe et parcours | Sandy brown |
| 255 | NoData | White / transparent |

---

## Accuracy & Validation

Accuracy is evaluated using **5-fold cross-validation**:
- The 89 valid training points are split into 5 folds
- Each fold trains on 80% and tests on 20% — every sample is tested exactly once
- Final reported accuracy = mean ± standard deviation across all 5 folds

This is much more reliable than a single train/test split with only 89 points.

A confusion matrix aggregated across all folds is printed for the CNN and SVM, showing exactly which classes are confused with each other.

**Current results (with 89 samples, 10 classes, 9 bands):**

| Classifier | CV Accuracy |
|-----------|------------|
| CNN | ~60–65% |
| KNN | variable |
| SVM | variable |

---

## GPU Support

The **CNN** automatically uses an NVIDIA GPU if one is detected:

```
Device : cuda
GPU : NVIDIA GeForce GTX 1650  (4095 MB VRAM)
```

- CNN training and full-image inference run on GPU
- KNN and SVM always run on CPU (scikit-learn does not use GPU)
- Inference batch size is automatically set to `8192` on GPU vs `1024` on CPU

To enable GPU, install the CUDA build of PyTorch:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps
```

---

## Improving Accuracy

The main limiting factor is the **number of training samples**. With 89 points and 5 classes having only 1–2 samples, no algorithm can reliably learn all 10 classes.

### Most impactful: Add more training points

In QGIS, digitize more points for rare classes — especially:

| Class | Current samples | Recommended |
|-------|----------------|-------------|
| Cultures d'été | 1 | ≥ 10 |
| Habitat | 1 | ≥ 10 |
| Jachère | 2 | ≥ 10 |
| Oliviers | 1 | ≥ 10 |
| Plan d'eau permanent | 1 | ≥ 10 |

Save the updated shapefile as `Training_Samples.shp` and re-run.

### Other options (already implemented)

| Improvement | Status |
|-------------|--------|
| 5-Fold cross-validation | Done |
| Spectral indices (NDVI, NDWI, NDBI) | Done |
| Data augmentation (flip/rotate/noise) | Done |
| Focal Loss for CNN | Done |
| BatchNorm + Dropout in CNN | Done |
| Cosine Annealing LR scheduler | Done |
| SVM with RBF kernel | Done |
| GPU-accelerated inference | Done |

---

## Known Limitations

- **1-sample classes** (Cultures d'été, Habitat, Oliviers, Plan d'eau permanent): predictions for these classes on the full image are unreliable regardless of algorithm. The model learns from 1 real point augmented to 15 copies of the same location — the decision boundary is not meaningful.
- **Non-stratified CV**: because 5 classes have fewer than 5 samples, standard stratified k-fold cannot be used. A regular KFold is used instead, which means rare classes may not appear in some test folds.
- **CPU inference speed**: KNN and SVM inference over ~94 million pixels takes several minutes on CPU. Only CNN benefits from GPU acceleration.
- **Sentinel-2 band order**: the spectral indices assume a specific band order (B2, B3, B4, B8, B11, B12). If your raster has a different order, update the `IDX_*` constants at the top of `classify.py`.
