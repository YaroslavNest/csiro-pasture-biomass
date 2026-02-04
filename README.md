# CSIRO-MLA Pasture Biomass Estimation

Repository with experiments for the Kaggle competition  
**CSIRO-MLA Pasture Biomass Estimation**.

**Task:**  
Given a single pasture image, predict **5 continuous biomass-related targets**.  
Evaluation metric: **weighted R²** over the 5 targets.

The repository contains:
- one **baseline CNN model**
- two **final experiments** with more advanced architectures.

---

## Notebook 0 — ResNet18 Baseline

**Location:** `notebooks/`  
**Description:**  
Image-only baseline using a pretrained **ResNet18**.

### Key points

- **Input:** resized images (ImageNet normalization)
- **Model:**
  - ResNet18 pretrained on ImageNet
  - simple regression head with **5 outputs**
- **Training:**
  - **5-fold cross-validation**
  - OOF predictions collected
- **Inference:**
  - averaging predictions from all 5 folds

### Result

- OOF weighted R²: **≈ 0.44**
- Public leaderboard weighted R²: **≈ 0.46**

This notebook serves as a **reference baseline** and sanity check for further experiments.

---

## Notebook 1 — CNN Ensemble (ResNet + ConvNeXt)

**File:**  
`ens4_r34_r50_convnext_tiny_0.45507.ipynb`

### Approach

An **image-only ensemble** of four convolutional models trained on the full dataset (no cross-validation).

### Data & Augmentations

Three augmentation setups:

- **256×256** with `RandomResizedCrop`
- **384×384** with `RandomResizedCrop`
- **384×384** with simple `Resize`

Common augmentations:

- horizontal flip
- color jitter
- ImageNet normalization

### Models

Four independently trained models:

- **ResNet34** — 256×256
- **ResNet50** — 384×384
- **ResNet34** — 384×384 (Resize-only)
- **ConvNeXt-Tiny** — 256×256

All backbones use ImageNet pretrained weights with a lightweight regression head for **5 targets**.

### Ensembling & Post-processing

Blending scheme:

```text
0.3 * ResNet34 +
0.3 * ResNet50 +
0.3 * ConvNeXt +
0.1 * ResNet34 (Resize-only)
```
Additional post-processing:

- non-negativity constraints
- ridge stacking for the *Dry_Dead_g* target

### Result

- **Private score:** **0.45507**

---

## Notebook 2 — DINO-ViT Regressor

**File:**  
`vit_score_0.52560.ipynb`

### Approach

A **single-model** solution based on a Vision Transformer pretrained with **DINO self-supervised learning**.

### Data & Augmentations

- **Input resolution:** **384×384**
- **Augmentations:**
  - horizontal & vertical flips
  - color jitter
  - resize + ImageNet normalization

### Model

- **Backbone:** **ViT-Small (DINO pretrained)**
- **Architecture:**
  - DINO backbone
  - **5 independent regression heads** (one per target)

### Training

- **Cross-validation:** **StratifiedKFold**
  - stratification by **State**
  - seed selected to minimize fold variance
- **Loss:** **Weighted SmoothL1**, aligned with competition metric

No ensembling and no post-processing.

### Result

- **Private score:** **0.56297**

---

## Notes

- Only notebooks are included; **datasets and model weights are not stored**.
- The repository intentionally keeps:
  - a simple baseline,
  - and two stronger, conceptually different solutions (CNN ensemble vs ViT+DINO).
