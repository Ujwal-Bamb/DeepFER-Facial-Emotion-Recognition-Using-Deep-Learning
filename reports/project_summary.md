# DeepFER Project Summary

## Executive Summary

DeepFER classifies facial expressions into 7 emotion categories (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`) using a reproducible PyTorch pipeline. The repository separates raw data from source code, audits image integrity and cross-split SHA-256 leakage before training, addresses severe class imbalance (`disgust` has 436 train images vs. 7,164 for `happy`) with inverse-frequency class weights, tracks runs with CSV and MLflow logs, explains predictions via Grad-CAM, and supports smoothed real-time webcam inference.

## Verified Dataset Audit Findings (`reports/audit_report.json`)

Actual results computed on one copy of the raw local archive:

- **Counts & integrity**: `28,821` train / `7,066` validation (`35,887` total), `0` corrupt files, all `48x48` grayscale (`L`) JPEGs.
- **Blank / dark frames**: `18` images have brightness `< 15`, of which `12` are completely blank (`Brightness == 0`), leaving `6` additional very dark images.
- **Duplicates & leakage**: `34,034` unique SHA-256 hashes, `1,516` duplicate hash groups (`1,853` extra duplicate copies), `57` conflicting-label hashes (`160` records), and **`510` overlapping train-validation hashes** (`1,212` records).
- **Notebook status**: `notebooks/DeepFER_Capstone.ipynb` is refactored into 15 parts with canonical label mapping (`angry: 0, sad: 1, happy: 2, fear: 3, neutral: 4, disgust: 5, surprise: 6`), deduplicated 70/15/15 split, fixed `128 * 6 * 6` flatten in `CustomEmotionCNN`, frozen BatchNorm `.eval()` handling in `MobileNetV2`, validation-based model selection, and grayscale->3ch inference preprocessing. Training in Parts 9-11 is guarded by `RUN_TRAINING = False` (pending GPU execution).

## Error Analysis Notes

Fill in exact model metrics after running training on GPU:

- **Class imbalance**: `disgust` represents roughly 1.5% of the training split (436/28,821), while `happy` represents roughly 24.9% (7,164/28,821). Track Macro F1 alongside accuracy so majority classes do not mask minority-class failures.
- **Common confusion pairs to inspect**:
  - `fear` vs. `surprise` (similar raised eyebrows and open mouth)
  - `angry` vs. `sad` vs. `neutral` (subtle brow and mouth curvature cues at 48x48)
  - `disgust` vs. `angry` (small training support for `disgust`)
- **Visual checks**: Generate Grad-CAM overlays and misclassification grids with `src/evaluation/gradcam.py` and save figures to `reports/figures/`. Verify that the model attends to eyes, brows, and mouth rather than background borders.
- **Leakage and duplicates**: Because `510` overlapping SHA-256 hashes were detected across `train` and `validation`, document this limitation clearly in final evaluation and consider creating a deduplicated CSV manifest before finalizing benchmark numbers.

## 15-25 Minute Presentation Outline

1. **Problem Framing and Use Cases (2 min)**: 7-class FER objective, real-world applications (UX testing, driver monitoring, accessibility), and privacy considerations.
2. **Dataset Overview and Audit (3 min)**: Class distribution (28,821 train / 7,066 validation), severe `disgust` imbalance, corrupt-file checks, resolution check, and SHA-256 leakage check.
3. **Preprocessing and Data Pipeline (3 min)**: Grayscale vs. RGB pipelines, training augmentations (horizontal flip, small rotation, affine shift, brightness/contrast jitter), and `EmotionDataset` loader.
4. **Modeling Strategy (4 min)**: Compact `CustomEmotionCNN` baseline (48x48 grayscale) vs. pretrained `MobileNetV2` transfer learning (96x96 RGB, two-stage freeze/unfreeze fine-tuning) with weighted CrossEntropyLoss. Optional comparison backbones: `resnet18`, `efficientnet_b0`, `mobilenet_v3_small`.
5. **Training Setup and Tracking (3 min)**: Reproducible seeding, AdamW, ReduceLROnPlateau, early stopping on Macro F1, CSV and MLflow logging.
6. **Results, Error Analysis, and Grad-CAM (5 min)**: Metrics table, confusion matrix walkthrough, misclassification grid, Grad-CAM attention checks.
7. **Real-Time Demo and Next Steps (3 min)**: Haar face detector, padded ROI crop, rolling probability smoothing, limitations, and future improvements.

## Interview Q&A

- **Why track Macro F1 in addition to accuracy?**
  With 16x more `happy` samples than `disgust` samples, accuracy heavily rewards majority classes. Macro F1 weights every emotion equally.
- **How do you prevent train/validation leakage?**
  `src/data/audit.py` computes SHA-256 digests for every valid image and `verify_no_hash_overlap` checks for exact duplicates shared across splits.
- **Why use AdaptiveAvgPool2d in CustomEmotionCNN?**
  It decouples the convolutional backbone from a fixed input resolution, allowing both 48x48 and 64x64+ experiments without changing linear layer dimensions.
- **Why smooth probabilities in the webcam demo?**
  Frame-by-frame softmax predictions jitter under slight lighting or pose shifts. A rolling mean over the last `N` frames stabilizes the displayed emotion and confidence.
- **How do you handle fine-tuning pretrained backbones?**
  Start with `freeze_backbone(model)` to train only the new classification head, then call `unfreeze_last_n_layers` or `unfreeze_all` with a lower learning rate to adapt deeper features without catastrophic forgetting.
