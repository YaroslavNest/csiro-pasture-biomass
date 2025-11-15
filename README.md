# CSIRO-MLA Pasture Biomass Estimation — ResNet18 Baseline

Repository for my solution to the **CSIRO-MLA Pasture Biomass Estimation** Kaggle competition.

## Task

Given a single pasture image, predict **5 continuous targets** related to pasture biomass.  
The competition metric is a **weighted R² score** over the 5 targets (with weights defined in the competition).

This repository currently contains an **image-only baseline** using a pretrained ResNet18.

## Approach (current baseline)

### Data

- Only image data is used (no tabular features yet).
- Original image size: **2000×1000**.
- Preprocessing:
  - Resize to **224×224**.
  - Normalization with standard ImageNet statistics (as used for ResNet).

### Model

- Backbone: **ResNet18** pretrained on ImageNet.
- The original classification head is replaced with:
  - a small regression head,
  - dropout,
  - **5 outputs** (one per target).

### Training

- Loss: **SmoothL1Loss (Huber)**.
- Optimizer: **AdamW**.
- Learning rate scheduler: standard LR scheduler (step-based / cosine; see notebook for details).
- Cross-validation: **5-fold** CV on training data.
- For each fold:
  - train on 4 folds, validate on 1 fold,
  - save the best model checkpoint.

During cross-validation, I collect **out-of-fold (OOF) predictions** for every training sample:
- each object is predicted by a model that **never saw it during training**;
- this gives a **honest OOF estimate** of model quality.

### Inference & Ensembling

- I train **5 separate models** (one per fold).
- On the test set, I run inference with all 5 models and **average** their predictions:
  - this gives the final submission file.

## Results

- OOF weighted R²: **≈ 0.4419**
- Public leaderboard weighted R²: **≈ 0.46**

The close match between OOF and public leaderboard scores suggests that the cross-validation setup is reasonably well aligned with the competition.

## Repository structure

```text
csiro-pasture-biomass-baseline/
  notebooks/
    01_resnet18_images_only_5fold.ipynb   # main baseline notebook
  models/
    01_resnet18_images_only_5fold/
      resnet18_fold1.pt                     # model trained on fold 1
      resnet18_fold2.pt                     # model trained on fold 2
      resnet18_fold3.pt		            # model trained on fold 3
      resnet18_fold4.pt                     # model trained on fold 4
      resnet18_fold5.pt                     # model trained on fold 5
  README.md
  .gitignore
