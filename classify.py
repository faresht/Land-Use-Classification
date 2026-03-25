#!/usr/bin/env python3
"""
Land Use Classification Pipeline
─────────────────────────────────
Inputs : tif - Band_11.tif      – multi-band GeoTIFF
         Training_Samples.shp   – point shapefile with a "Classes" column
Outputs: classification_cnn.tif – CNN prediction map (uint8)
         classification_knn.tif – KNN prediction map (uint8)

Run with:
    python classify.py
"""

# ==============================================================================
# Imports
# ==============================================================================
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import rasterio
from rasterio.transform import rowcol
import geopandas as gpd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import confusion_matrix, accuracy_score
from numpy.lib.stride_tricks import sliding_window_view

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==============================================================================
# Configuration
# ==============================================================================
RASTER_PATH = "tif - Band_11.tif"
SHAPE_PATH  = "Training_Samples.shp"
CNN_OUT     = "classification_cnn.tif"
KNN_OUT     = "classification_knn.tif"
SVM_OUT     = "classification_svm.tif"

PATCH_SIZE  = 21          # spatial patch size for CNN (must be odd)
HALF        = PATCH_SIZE // 2   # half-width for centred patch
CNN_EPOCHS  = 60
CNN_BATCH   = 64          # training mini-batch size
INFER_BATCH = 8192 if torch.cuda.is_available() else 1024   # larger on GPU
KNN_K       = 3
KNN_BATCH   = 100_000     # pixels per KNN batch (memory control)
CV_FOLDS    = 5           # number of cross-validation folds
AUG_MIN     = 15          # augment rare classes up to this many samples per fold

# Spectral index configuration (0-based band indices in the raster)
# Typical 6-band Sentinel-2 order: B2=0, B3=1, B4=2, B8=3, B11=4, B12=5
# Set to None for a band that does not exist in your raster.
IDX_RED  = 2   # Red  (B4)  — used for NDVI
IDX_NIR  = 3   # NIR  (B8)  — used for NDVI, NDWI, NDBI
IDX_GREEN= 1   # Green(B3)  — used for NDWI
IDX_SWIR = 4   # SWIR1(B11) — used for NDBI (None if only 4 bands)


# ==============================================================================
# SECTION 1 – Data Loading
# ==============================================================================
print("=" * 64)
print("SECTION 1 – Data Loading")
print("=" * 64)

# Guard against missing files
for path in (RASTER_PATH, SHAPE_PATH):
    if not os.path.exists(path):
        sys.exit(f"ERROR: file not found → {path}")

# ── 1a. Load raster ────────────────────────────────────────────────────────
with rasterio.open(RASTER_PATH) as src:
    raster_crs  = src.crs
    raster_tf   = src.transform
    raster_meta = src.meta.copy()
    nodata_val  = src.nodata
    bands_chw   = src.read().astype(np.float32)   # (n_bands, H, W)
    H, W        = src.height, src.width
    n_bands     = src.count

image = np.transpose(bands_chw, (1, 2, 0))        # → (H, W, n_bands)

# Handle NoData: replace fill values with 0 and record their locations
nodata_mask = np.zeros((H, W), dtype=bool)
if nodata_val is not None:
    nodata_mask = np.any(image < -1e30, axis=2)   # catches -3.4e38 fill
    image[nodata_mask] = 0.0
    print(f"  NoData pixels : {nodata_mask.sum():,} ({nodata_mask.mean()*100:.1f}%)")

print(f"Raster    | shape {image.shape}   bands={n_bands}   CRS: {raster_crs}")
if H * W > 5_000_000:
    print(f"  NOTE: Large image ({H}×{W} = {H*W:,} px). "
          f"CNN sliding-window inference will take several minutes on CPU.")

# ── 1b. Load shapefile and reproject if needed ─────────────────────────────
gdf = gpd.read_file(SHAPE_PATH)
print(f"Shapefile | {len(gdf)} points   CRS: {gdf.crs}")
print(f"Columns   | {list(gdf.columns)}")

if gdf.crs is None:
    print("  WARNING: shapefile has no CRS — assuming raster CRS.")
    gdf = gdf.set_crs(raster_crs)
elif gdf.crs != raster_crs:
    print(f"  Reprojecting shapefile: {gdf.crs} → {raster_crs}")
    gdf = gdf.to_crs(raster_crs)

# ── 1c. Extract pixel row/col indices for each training point ──────────────
valid_rows, valid_cols, valid_idx = [], [], []
for i, geom in enumerate(gdf.geometry):
    row, col = (int(v) for v in rowcol(raster_tf, geom.x, geom.y))
    if not (0 <= row < H and 0 <= col < W):
        print(f"  [skip] point #{i}: (row={row}, col={col}) out of raster bounds")
    elif nodata_mask[row, col]:
        print(f"  [skip] point #{i}: falls on a NoData pixel")
    else:
        valid_rows.append(row)
        valid_cols.append(col)
        valid_idx.append(i)

if not valid_idx:
    sys.exit("ERROR: No valid training points within raster extent.")

gdf      = gdf.iloc[valid_idx].reset_index(drop=True)
rows_arr = np.array(valid_rows, dtype=np.int32)   # (N,)
cols_arr = np.array(valid_cols, dtype=np.int32)   # (N,)

# Raw pixel values at each training point (all bands)
pixel_vals = image[rows_arr, cols_arr, :]          # (N, n_bands)
labels_raw = gdf["Classes"].values

# ── 1d. Encode class labels as integers 0..K-1 ─────────────────────────────
le          = LabelEncoder()
labels_enc  = le.fit_transform(labels_raw).astype(np.int64)  # (N,)
num_classes = len(le.classes_)

# ── 1e. Report class distribution (keep all classes) ────────────────────────
cls_counts = np.bincount(labels_enc)
rare = [le.classes_[i] for i, c in enumerate(cls_counts) if c < 5]
if rare:
    print(f"  Rare classes (< 5 samples — will be augmented): {rare}")

print(f"\nValid samples : {len(labels_enc)}")
print(f"Num classes   : {num_classes}   → {list(le.classes_)}")

# ── 1e. Per-band min-max normalisation (using full image statistics) ────────
band_min   = image.min(axis=(0, 1))                # (4,)
band_max   = image.max(axis=(0, 1))                # (4,)
band_range = np.where(band_max - band_min > 0, band_max - band_min, 1.0)

image_norm = (image - band_min) / band_range       # (H, W, n_bands)  values ∈ [0, 1]
# Re-zero the nodata pixels after normalisation
image_norm[nodata_mask] = 0.0
print(f"Band min  : {band_min}")
print(f"Band max  : {band_max}")

# ── 1f. Compute spectral indices and append as extra channels ───────────────
def _safe_index(A, B):
    """Compute (A-B)/(A+B), returning 0 where denominator is near zero."""
    denom = A + B
    return np.where(np.abs(denom) > 1e-6, (A - B) / denom, 0.0).astype(np.float32)

extra_bands = []
if IDX_RED is not None and IDX_NIR is not None and IDX_RED < n_bands and IDX_NIR < n_bands:
    ndvi = _safe_index(image[:, :, IDX_NIR], image[:, :, IDX_RED])
    ndvi_norm = (ndvi + 1.0) / 2.0          # map [-1,1] → [0,1]
    ndvi_norm[nodata_mask] = 0.0
    extra_bands.append(ndvi_norm)
    print("  Added NDVI as extra band")

if IDX_GREEN is not None and IDX_NIR is not None and IDX_GREEN < n_bands and IDX_NIR < n_bands:
    ndwi = _safe_index(image[:, :, IDX_GREEN], image[:, :, IDX_NIR])
    ndwi_norm = (ndwi + 1.0) / 2.0
    ndwi_norm[nodata_mask] = 0.0
    extra_bands.append(ndwi_norm)
    print("  Added NDWI as extra band")

if IDX_SWIR is not None and IDX_NIR is not None and IDX_SWIR < n_bands and IDX_NIR < n_bands:
    ndbi = _safe_index(image[:, :, IDX_SWIR], image[:, :, IDX_NIR])
    ndbi_norm = (ndbi + 1.0) / 2.0
    ndbi_norm[nodata_mask] = 0.0
    extra_bands.append(ndbi_norm)
    print("  Added NDBI as extra band")

if extra_bands:
    extra_stack = np.stack(extra_bands, axis=2)   # (H, W, n_extra)
    image_norm  = np.concatenate([image_norm, extra_stack], axis=2)
    n_bands     = image_norm.shape[2]
    print(f"  Total bands after indices : {n_bands}")
else:
    print("  No spectral indices added (check IDX_* config)")


# ==============================================================================
# Helper: Augmentation Functions
# ==============================================================================
_rng = np.random.default_rng(SEED)   # shared RNG for all augmentation

def _transform_patch(p, t_id):
    """Apply one of 6 deterministic/stochastic transforms to patch (C, H, W)."""
    if t_id == 0: return p[:, :, ::-1].copy()                           # flip W
    if t_id == 1: return p[:, ::-1, :].copy()                           # flip H
    if t_id == 2: return np.rot90(p, k=1, axes=(1, 2)).copy()           # 90°
    if t_id == 3: return np.rot90(p, k=2, axes=(1, 2)).copy()           # 180°
    if t_id == 4: return np.rot90(p, k=3, axes=(1, 2)).copy()           # 270°
    return np.clip(p + _rng.normal(0, .03, p.shape).astype(np.float32), 0, 1)  # noise

N_TRANSFORMS = 6

def augment_to_min(patches, labels, min_count):
    """
    Augment CNN patches so every class reaches min_count training samples.
    Applies flip / rotation / noise transforms to existing samples.
    patches : (N, C, H, W)  float32
    labels  : (N,)           int64
    """
    n_cls = int(labels.max()) + 1
    aug_p, aug_l = [], []
    for cls in range(n_cls):
        idx  = np.where(labels == cls)[0]
        n    = len(idx)
        if n == 0 or n >= min_count:
            continue
        src  = patches[idx]
        need = min_count - n
        for i in range(need):
            p = src[i % n].copy()
            aug_p.append(_transform_patch(p, (i // max(n, 1)) % N_TRANSFORMS)[None])
            aug_l.append(cls)
    if aug_p:
        patches = np.concatenate([patches] + aug_p, axis=0).astype(np.float32)
        labels  = np.concatenate([labels, np.array(aug_l, dtype=np.int64)])
    return patches, labels

def oversample_to_min(X, y, min_count):
    """
    Oversample rare KNN pixel-value rows by duplicating with small Gaussian noise.
    X : (N, n_bands)  float32
    y : (N,)           int64
    """
    n_cls = int(y.max()) + 1
    X_aug, y_aug = [], []
    for cls in range(n_cls):
        idx  = np.where(y == cls)[0]
        n    = len(idx)
        if n == 0 or n >= min_count:
            continue
        src  = X[idx]
        need = min_count - n
        for i in range(need):
            noise = _rng.normal(0, .02, src[i % n].shape).astype(np.float32)
            X_aug.append(src[i % n] + noise)
            y_aug.append(cls)
    if X_aug:
        X = np.concatenate([X, np.array(X_aug, dtype=np.float32)])
        y = np.concatenate([y, np.array(y_aug, dtype=np.int64)])
    return X, y


# ==============================================================================
# SECTION 2 – CNN Model (PyTorch)
# ==============================================================================
print("\n" + "=" * 64)
print("SECTION 2 – CNN Model (PyTorch)")
print("=" * 64)

# ── 2a. Zero-pad normalised image so every pixel can be a patch centre ──────
#   Original pixel (r, c) maps to padded pixel (r+HALF, c+HALF).
#   Its centred patch occupies padded rows/cols [r, r+PATCH_SIZE).
image_padded = np.pad(
    image_norm,
    ((HALF, HALF), (HALF, HALF), (0, 0)),
    mode="constant",
    constant_values=0.0
)   # shape: (H + PATCH_SIZE-1, W + PATCH_SIZE-1, n_bands)

# ── 2b. Extract training patches ────────────────────────────────────────────
print(f"Extracting {len(rows_arr)} training patches ({PATCH_SIZE}×{PATCH_SIZE}×{n_bands}) …")
patches = np.stack(
    [image_padded[r : r + PATCH_SIZE, c : c + PATCH_SIZE, :]
     for r, c in zip(rows_arr, cols_arr)],
    axis=0
)                                                   # (N, 15, 15, n_bands)
patches = np.transpose(patches, (0, 3, 1, 2)).astype(np.float32)
                                                    # (N, n_bands, 15, 15) — PyTorch format

# ── 2c. CNN architecture ─────────────────────────────────────────────────────
class LandUseCNN(nn.Module):
    """
    Input  : (N, n_bands, P, P)   where P = PATCH_SIZE
    Block 1: Conv(n_bands→32,k=3) → BN → ReLU → Conv(32→32,k=3) → BN → ReLU → MaxPool2
    Block 2: Conv(32→64,k=3,pad=1)→ BN → ReLU
    Flatten → FC(flat→128) → Dropout(0.3) → ReLU → FC(128→num_classes)

    Spatial flow for P=21:
      21 → conv(k=3)→19 → conv(k=3)→17 → maxpool(2)→8 → conv(pad=1)→8
      flat = 64 * 8 * 8 = 4096
    """
    def __init__(self, n_bands: int, n_classes: int, patch: int = PATCH_SIZE):
        super().__init__()
        spatial = (patch - 4) // 2   # size after 2×conv(k=3) + MaxPool(2)
        flat    = 64 * spatial * spatial
        self.net = nn.Sequential(
            nn.Conv2d(n_bands, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(flat, 128),
            nn.Dropout(0.3),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
if device.type == "cpu":
    print("  NOTE: Running on CPU. To enable your GTX 1650 GPU, install CUDA PyTorch:")
    print("  pip install torch --index-url https://download.pytorch.org/whl/cu121")
else:
    print(f"  GPU : {torch.cuda.get_device_name(0)}  "
          f"({torch.cuda.get_device_properties(0).total_memory // 1024**2} MB VRAM)")

# Focal Loss: down-weights easy, well-classified examples so the model
# focuses training effort on hard / rare classes (gamma=2 is standard).
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce  = F.cross_entropy(logits, targets, reduction="none")
        pt  = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

criterion = FocalLoss(gamma=2.0)
print("Loss : Focal Loss (gamma=2)")

counts = np.bincount(labels_enc).astype(np.int32)
print("Class sample counts (augmentation will raise all to >= AUG_MIN per fold):")
for name, c in zip(le.classes_, counts):
    bar = "#" * int(min(c, 20))
    print(f"  {name:<30}  n={c:3d}  {bar}")

# ── 2d. 5-Fold Cross-Validation ──────────────────────────────────────────────
# Each fold trains a completely fresh model on 80% of samples and evaluates
# on the remaining 20%. Every sample is tested exactly once across all folds
# → far more reliable than a single 80/20 split with only 90 points.
min_class_count = int(np.bincount(labels_enc).min())
if min_class_count >= CV_FOLDS:
    kf      = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    cv_iter = kf.split(patches, labels_enc)
    print(f"\nCNN {CV_FOLDS}-Fold Stratified CV …")
else:
    from sklearn.model_selection import KFold
    kf      = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    cv_iter = kf.split(patches)
    rare = [le.classes_[i] for i, c in enumerate(np.bincount(labels_enc)) if c < CV_FOLDS]
    print(f"\nCNN {CV_FOLDS}-Fold CV (non-stratified — rare classes: {rare}) …")

fold_accs, all_true, all_pred = [], [], []

for fold, (tr_idx, te_idx) in enumerate(cv_iter, start=1):
    X_tr_f = patches[tr_idx];  y_tr_f = labels_enc[tr_idx]
    X_te_f = patches[te_idx];  y_te_f = labels_enc[te_idx]

    # Augment rare classes in this fold's training split to AUG_MIN samples each
    X_tr_f, y_tr_f = augment_to_min(X_tr_f, y_tr_f, AUG_MIN)

    # Fresh model and optimiser for each fold
    fold_model = LandUseCNN(n_bands, num_classes).to(device)
    fold_opt   = torch.optim.Adam(fold_model.parameters(), lr=1e-3)
    fold_sch   = torch.optim.lr_scheduler.CosineAnnealingLR(fold_opt, T_max=CNN_EPOCHS)
    ds = TensorDataset(torch.FloatTensor(X_tr_f), torch.LongTensor(y_tr_f))
    dl = DataLoader(ds, batch_size=CNN_BATCH, shuffle=True)

    fold_model.train()
    for _ in range(CNN_EPOCHS):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            fold_opt.zero_grad()
            criterion(fold_model(xb), yb).backward()
            fold_opt.step()
        fold_sch.step()

    fold_model.eval()
    with torch.no_grad():
        preds = fold_model(
            torch.FloatTensor(X_te_f).to(device)
        ).argmax(1).cpu().numpy()

    acc = accuracy_score(y_te_f, preds)
    fold_accs.append(acc)
    all_true.extend(y_te_f.tolist())
    all_pred.extend(preds.tolist())
    print(f"  Fold {fold}/{CV_FOLDS}  acc = {acc*100:.2f}%"
          f"  (train={len(X_tr_f)} w/ aug, test={len(te_idx)})")

cnn_cv_mean = float(np.mean(fold_accs))
cnn_cv_std  = float(np.std(fold_accs))
print(f"\nCNN CV Accuracy : {cnn_cv_mean*100:.2f}% ± {cnn_cv_std*100:.2f}%")
print("CNN Aggregated Confusion Matrix (all folds — every sample tested once):")
print(confusion_matrix(all_true, all_pred))
cnn_acc = cnn_cv_mean

# ── 2e. Train final CNN on ALL data + augmented (for full-image inference) ───
patches_aug, labels_aug = augment_to_min(patches, labels_enc, AUG_MIN)
n_real, n_total = len(patches), len(patches_aug)
print(f"\nTraining final CNN: {n_real} real + {n_total - n_real} augmented"
      f" = {n_total} total samples …")
model     = LandUseCNN(n_bands, num_classes).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CNN_EPOCHS)

full_ds = TensorDataset(torch.FloatTensor(patches_aug), torch.LongTensor(labels_aug))
full_dl = DataLoader(full_ds, batch_size=CNN_BATCH, shuffle=True)

model.train()
for epoch in range(1, CNN_EPOCHS + 1):
    epoch_loss = 0.0
    for xb, yb in full_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(xb)
    scheduler.step()
    print(f"  Epoch [{epoch:2d}/{CNN_EPOCHS}]  avg loss: {epoch_loss / n_total:.4f}")

# ── 2g. Full-image sliding-window inference ──────────────────────────────────
#
#   For row r in [0, H):
#     Strip  = image_padded[r : r+PATCH_SIZE, :, :]   shape (15, W+14, 4)
#     sliding_window_view(strip, (15,15), axis=(0,1))  shape (1, W, 4, 15, 15)
#     → wins[0] has shape (W, 4, 15, 15) — one patch per pixel in the row
#
print("\nCNN inference on full image (sliding window) …")
cnn_map = np.zeros((H, W), dtype=np.uint8)

model.eval()
with torch.no_grad():
    for row in range(H):
        if row % 200 == 0:
            print(f"  row {row:5d} / {H}", flush=True)

        # Strip from padded image covering current row's patch neighbourhood
        strip = image_padded[row : row + PATCH_SIZE, :, :]  # (15, W+14, n_bands)

        # Create all W patches for this row using a zero-copy stride view
        # Output: (1, W, n_bands, PATCH_SIZE, PATCH_SIZE)
        wins = sliding_window_view(strip, (PATCH_SIZE, PATCH_SIZE), axis=(0, 1))[0]
        # wins shape: (W, n_bands, 15, 15)

        # Predict in mini-batches
        row_preds = []
        for i in range(0, W, INFER_BATCH):
            batch = torch.FloatTensor(
                np.ascontiguousarray(wins[i : i + INFER_BATCH])
            ).to(device)
            row_preds.append(model(batch).argmax(1).cpu().numpy())

        cnn_map[row] = np.concatenate(row_preds)

# Restore NoData pixels → 255 (no valid class)
cnn_map[nodata_mask] = 255

# ── 2h. Save CNN output GeoTIFF ──────────────────────────────────────────────
#
# Colormap: maps each class index (0–9) to a distinct RGB colour so the map
# is not black when opened in QGIS, ArcGIS, or any image viewer.
# Class order follows le.classes_ (alphabetical after LabelEncoder fit).
# 255 = NoData → white.
CLASS_COLORS = [
    (255, 220,  50),   # 0  Cultures d'été          — yellow
    (144, 238, 144),   # 1  Cultures pluviales       — light green
    ( 34, 139,  34),   # 2  Cultures pérennes        — forest green
    (  0,  80,   0),   # 3  Forêt                    — dark green
    (220,  50,  50),   # 4  Habitat                  — red
    (210, 180, 140),   # 5  Jachère                  — tan
    (107, 142,  35),   # 6  Maquis et garrigue       — olive
    (154, 205,  50),   # 7  Oliviers                 — yellow-green
    (  0, 105, 148),   # 8  Plan d'eau permanent     — blue
    (205, 133,  63),   # 9  Steppe et parcours       — sandy brown
]
# Build rasterio colormap dict  {value: (R, G, B, A)}
CMAP = {i: (*rgb, 255) for i, rgb in enumerate(CLASS_COLORS)}
CMAP[255] = (255, 255, 255, 0)   # NoData → transparent white

out_meta = raster_meta.copy()
out_meta.update({"count": 1, "dtype": "uint8", "nodata": 255})
with rasterio.open(CNN_OUT, "w", **out_meta) as dst:
    dst.write(cnn_map, 1)
    dst.write_colormap(1, CMAP)
print(f"Saved → {CNN_OUT}")


# ==============================================================================
# SECTION 3 – KNN Model (scikit-learn)
# ==============================================================================
print("\n" + "=" * 64)
print(f"SECTION 3 – KNN Model (scikit-learn, k={KNN_K})")
print("=" * 64)

# KNN uses per-point pixel values (all bands + spectral indices)
pv_norm = image_norm[rows_arr, cols_arr, :]        # (N, n_bands) — already normalised

# ── 3a. 5-Fold CV for KNN with per-fold oversampling ─────────────────────────
if min_class_count >= CV_FOLDS:
    cv_knn     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    knn_splits = cv_knn.split(pv_norm, labels_enc)
    print(f"KNN {CV_FOLDS}-Fold Stratified CV …")
else:
    cv_knn     = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    knn_splits = cv_knn.split(pv_norm)
    print(f"KNN {CV_FOLDS}-Fold CV (non-stratified) …")

knn_fold_accs = []
for fold, (tr_idx, te_idx) in enumerate(knn_splits, start=1):
    X_tr_k = pv_norm[tr_idx];     y_tr_k = labels_enc[tr_idx]
    X_te_k = pv_norm[te_idx];     y_te_k = labels_enc[te_idx]

    X_tr_k_os, y_tr_k_os = oversample_to_min(X_tr_k, y_tr_k, AUG_MIN)

    fold_knn = KNeighborsClassifier(n_neighbors=KNN_K, n_jobs=-1)
    fold_knn.fit(X_tr_k_os, y_tr_k_os)
    acc = accuracy_score(y_te_k, fold_knn.predict(X_te_k))
    knn_fold_accs.append(acc)
    print(f"  Fold {fold}/{CV_FOLDS}  acc = {acc*100:.2f}%"
          f"  (train={len(X_tr_k_os)} w/ aug, test={len(te_idx)})")

knn_cv_mean = float(np.mean(knn_fold_accs))
knn_cv_std  = float(np.std(knn_fold_accs))
print(f"KNN CV Accuracy : {knn_cv_mean*100:.2f}% ± {knn_cv_std*100:.2f}%")
knn_acc = knn_cv_mean

# ── 3b. Fit final KNN on ALL data + oversampled (for full-image inference) ───
pv_aug, labels_knn_aug = oversample_to_min(pv_norm, labels_enc, AUG_MIN)
n_real_k = len(pv_norm)
print(f"\nFitting final KNN: {n_real_k} real + {len(pv_aug) - n_real_k} oversampled"
      f" = {len(pv_aug)} total …")
knn = KNeighborsClassifier(n_neighbors=KNN_K, n_jobs=-1)
knn.fit(pv_aug, labels_knn_aug)

# ── 3c. Full-image prediction (batched to control memory) ───────────────────
print("\nKNN inference on full image …")
img_flat = image_norm.reshape(-1, n_bands)
knn_flat = np.empty(H * W, dtype=np.uint8)

for i in range(0, H * W, KNN_BATCH):
    if i % 1_000_000 == 0:
        print(f"  pixel {i:10d} / {H * W}", flush=True)
    knn_flat[i : i + KNN_BATCH] = knn.predict(
        img_flat[i : i + KNN_BATCH]
    ).astype(np.uint8)

knn_map = knn_flat.reshape(H, W)
knn_map[nodata_mask] = 255

# ── 3d. Save KNN output GeoTIFF ──────────────────────────────────────────────
out_meta_k = raster_meta.copy()
out_meta_k.update({"count": 1, "dtype": "uint8", "nodata": 255})
with rasterio.open(KNN_OUT, "w", **out_meta_k) as dst:
    dst.write(knn_map, 1)
    dst.write_colormap(1, CMAP)
print(f"Saved → {KNN_OUT}")


# ==============================================================================
# SECTION 4 – SVM Model (scikit-learn, RBF kernel)
# ==============================================================================
print("\n" + "=" * 64)
print("SECTION 4 – SVM Model (scikit-learn, RBF kernel)")
print("=" * 64)

# SVM needs standardised (zero-mean, unit-variance) features — not just [0,1].
# We fit the scaler on training data only inside each fold to avoid data leakage.
# For final inference we fit on all training data.

if min_class_count >= CV_FOLDS:
    cv_svm     = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    svm_splits = cv_svm.split(pv_norm, labels_enc)
    print(f"SVM {CV_FOLDS}-Fold Stratified CV …")
else:
    cv_svm     = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    svm_splits = cv_svm.split(pv_norm)
    print(f"SVM {CV_FOLDS}-Fold CV (non-stratified) …")

svm_fold_accs, svm_all_true, svm_all_pred = [], [], []

for fold, (tr_idx, te_idx) in enumerate(svm_splits, start=1):
    X_tr_s = pv_norm[tr_idx];   y_tr_s = labels_enc[tr_idx]
    X_te_s = pv_norm[te_idx];   y_te_s = labels_enc[te_idx]

    # Oversample rare classes inside this fold's training split
    X_tr_s_os, y_tr_s_os = oversample_to_min(X_tr_s, y_tr_s, AUG_MIN)

    # Fit scaler on augmented training fold only
    scaler_fold = StandardScaler()
    X_tr_sc = scaler_fold.fit_transform(X_tr_s_os)
    X_te_sc = scaler_fold.transform(X_te_s)

    fold_svm = SVC(kernel="rbf", C=10.0, gamma="scale",
                   class_weight="balanced", random_state=SEED)
    fold_svm.fit(X_tr_sc, y_tr_s_os)
    preds_s = fold_svm.predict(X_te_sc)

    acc = accuracy_score(y_te_s, preds_s)
    svm_fold_accs.append(acc)
    svm_all_true.extend(y_te_s.tolist())
    svm_all_pred.extend(preds_s.tolist())
    print(f"  Fold {fold}/{CV_FOLDS}  acc = {acc*100:.2f}%"
          f"  (train={len(X_tr_sc)} w/ aug, test={len(te_idx)})")

svm_cv_mean = float(np.mean(svm_fold_accs))
svm_cv_std  = float(np.std(svm_fold_accs))
print(f"SVM CV Accuracy : {svm_cv_mean*100:.2f}% ± {svm_cv_std*100:.2f}%")
print("SVM Aggregated Confusion Matrix (all folds):")
print(confusion_matrix(svm_all_true, svm_all_pred))
svm_acc = svm_cv_mean

# ── 4b. Fit final SVM on ALL data + oversampled ──────────────────────────────
pv_aug_s, labels_svm_aug = oversample_to_min(pv_norm, labels_enc, AUG_MIN)
n_real_s = len(pv_norm)
print(f"\nFitting final SVM: {n_real_s} real + {len(pv_aug_s) - n_real_s} oversampled"
      f" = {len(pv_aug_s)} total …")

scaler_final = StandardScaler()
pv_aug_sc = scaler_final.fit_transform(pv_aug_s)

svm = SVC(kernel="rbf", C=10.0, gamma="scale",
          class_weight="balanced", random_state=SEED)
svm.fit(pv_aug_sc, labels_svm_aug)
print(f"  Support vectors : {svm.n_support_.sum()} total")

# ── 4c. Full-image prediction (batched) ──────────────────────────────────────
print("\nSVM inference on full image …")
img_flat_s = scaler_final.transform(image_norm.reshape(-1, n_bands))
svm_flat   = np.empty(H * W, dtype=np.uint8)

for i in range(0, H * W, KNN_BATCH):
    if i % 1_000_000 == 0:
        print(f"  pixel {i:10d} / {H * W}", flush=True)
    svm_flat[i : i + KNN_BATCH] = svm.predict(
        img_flat_s[i : i + KNN_BATCH]
    ).astype(np.uint8)

svm_map = svm_flat.reshape(H, W)
svm_map[nodata_mask] = 255

# ── 4d. Save SVM output GeoTIFF ──────────────────────────────────────────────
out_meta_s = raster_meta.copy()
out_meta_s.update({"count": 1, "dtype": "uint8", "nodata": 255})
with rasterio.open(SVM_OUT, "w", **out_meta_s) as dst:
    dst.write(svm_map, 1)
    dst.write_colormap(1, CMAP)
print(f"Saved → {SVM_OUT}")


# ==============================================================================
# SECTION 5 – Output Summary
# ==============================================================================
print("\n" + "=" * 64)
print("SECTION 5 – Output Summary")
print("=" * 64)

print("\nClass Legend")
print(f"  {'Code':>4}   Class Name")
print(f"  {'─' * 4}   {'─' * 30}")
for code, name in zip(le.transform(le.classes_), le.classes_):
    print(f"  {int(code):>4}   {name}")

print(f"\nCNN {CV_FOLDS}-Fold CV Accuracy : {cnn_acc*100:.2f}% ± {cnn_cv_std*100:.2f}%")
print(f"KNN {CV_FOLDS}-Fold CV Accuracy : {knn_acc*100:.2f}% ± {knn_cv_std*100:.2f}%")
print(f"SVM {CV_FOLDS}-Fold CV Accuracy : {svm_acc*100:.2f}% ± {svm_cv_std*100:.2f}%")

best_name = max([("CNN", cnn_acc), ("KNN", knn_acc), ("SVM", svm_acc)], key=lambda x: x[1])
print(f"\nBest classifier : {best_name[0]}  ({best_name[1]*100:.2f}%)")

print("\nOutput files:")
print(f"  {CNN_OUT}  (CRS: {raster_crs})")
print(f"  {KNN_OUT}  (CRS: {raster_crs})")
print(f"  {SVM_OUT}  (CRS: {raster_crs})")
print("\nDone.")
