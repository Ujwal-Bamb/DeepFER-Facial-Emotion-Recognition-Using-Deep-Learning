# DeepFER: Facial Emotion Recognition

PyTorch pipeline for 7-class facial emotion recognition with dataset auditing, class-imbalance handling, baseline and transfer-learning models, Grad-CAM explainability, MLflow tracking, and a real-time webcam demo.

Raw images and trained model weights are intentionally excluded from Git tracking. Configure dataset location through `configs/train_config.yaml`, the `DEEPFER_DATA_DIR` environment variable, or a mounted Google Drive path in Colab.

## Emotion Classes and Dataset Counts

Counts reflect the local FER dataset split stored outside the repository at `../images`:

| Class Index | Emotion | Train Count | Validation Count | Total |
| --- | --- | ---: | ---: | ---: |
| 0 | angry | 3,993 | 960 | 4,953 |
| 1 | disgust | 436 | 111 | 547 |
| 2 | fear | 4,103 | 1,018 | 5,121 |
| 3 | happy | 7,164 | 1,825 | 8,989 |
| 4 | neutral | 4,982 | 1,216 | 6,198 |
| 5 | sad | 4,938 | 1,139 | 6,077 |
| 6 | surprise | 3,205 | 797 | 4,002 |
| **Total** | | **28,821** | **7,066** | **35,887** |

Note: If your extracted `images/` folder contains a nested duplicate `images/images/` directory, `src/data/audit.py` and `src/data/dataset.py` intentionally read only `train/<class>/` and `validation/<class>/`.

## Verified Dataset Audit Summary

Computed on one copy of the raw local archive (`35,887` total images, `0` corrupt):

- **Counts**: `28,821` train / `7,066` validation (`48x48` grayscale JPEG).
- **Low-brightness / blank frames**: `18` images have brightness `< 15`, of which `12` are completely blank (`Brightness == 0`), leaving `6` additional very dark images.
- **Duplicates & leakage**: `34,034` unique SHA-256 hashes, `1,516` duplicate hash groups (`1,853` extra duplicate copies), `57` conflicting-label hashes (`160` records), and `510` overlapping train-validation hashes (`1,212` records).
- **Notebook execution status**: Parts 1-4 carry verified local execution outputs and 15 saved charts under `reports/figures/`. Parts 5-15 are refactored and statically verified (`RUN_TRAINING = False`; GPU training pending in Colab).
- **Notebook design**: `notebooks/DeepFER_Capstone.ipynb` is **self-contained** for Google Colab portability (inline `CustomEmotionCNN` with fixed `128 * 6 * 6` flatten, inline `MobileNetV2` with frozen BatchNorm fix, and inline `RobustGradCAM`), while `src/` provides modular reusable scripts (`src/inference/realtime_demo.py`, etc.).

## Evaluation Metrics Summary

Update this table after each logged training run (`outputs/*_metrics.json` and MLflow). Do not commit fabricated numbers.

| Model | Input | Class Weights | Val Accuracy | Macro F1 | Weighted F1 | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| CustomEmotionCNN | 48x48 Gray | Yes | TBD | TBD | TBD | Baseline trained from scratch |
| MobileNetV2 | 96x96 RGB | Yes | TBD | TBD | TBD | Primary transfer learning (2-stage) |
| ResNet-18 | 224x224 RGB | Yes | TBD | TBD | TBD | Optional comparison backbone |
| EfficientNet-B0 | 224x224 RGB | Yes | TBD | TBD | TBD | Optional comparison backbone |

## Repository Structure

```text
deepfer-facial-emotion-recognition/
  configs/train_config.yaml
  notebooks/DeepFER_Capstone.ipynb
  reports/
    figures/.gitkeep
    project_summary.md
  src/
    config.py
    data/
      audit.py
      dataset.py
      transforms.py
    models/
      custom_cnn.py
      transfer_model.py
    training/train.py
    evaluation/
      metrics.py
      gradcam.py
    inference/realtime_demo.py
  tests/test_pipeline.py
  requirements.txt
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Audit images for corruption, resolutions, duplicates, and split leakage
python -m src.data.audit --data-dir "../images" --output reports/audit_report.json

# 2. Train baseline model (override path with DEEPFER_DATA_DIR if needed)
python -m src.training.train --config configs/train_config.yaml

# 3. Run unit tests
pytest -q

# 4. Run real-time webcam demo (after training)
python -m src.inference.realtime_demo --checkpoint outputs/best_model.pt
```

## Links and Pointers

- **GitHub Repository**: https://github.com/Ujwal-Bamb/DeepFER-Facial-Emotion-Recognition-Using-Deep-Learning
- **Capstone Notebook**: `notebooks/DeepFER_Capstone.ipynb`
- **Why the Dataset Is Hosted Externally**: Although the uncompressed `train/` (`28,821` files, `43.29 MB`) and `validation/` (`7,066` files, `10.60 MB`) splits total `53.89 MB`, pushing `35,887` individual image files to GitHub is slow/unsuitable for Git object storage and public redistribution of third-party facial images raises licensing and privacy concerns. Keep the dataset in **Google Drive** for Colab or locally outside the repo.
- **Google Colab Setup**:
  1. Ensure the dataset ZIP is stored in Google Drive at:
     ```text
     My Drive / data science project / DeepFER: Facial Emotion Recognition Using Deep Learning / Face Emotion Recognition Dataset.zip
     ```
     (Colab path: `/content/drive/MyDrive/Data Science project/ DeepFER: Facial Emotion Recognition Using Deep Learning/Face Emotion Recognition Dataset.zip` — note the capital `Data Science project` and the leading space before `DeepFER`).
  2. Open `notebooks/DeepFER_Capstone.ipynb` in Google Colab, select **Runtime -> Change runtime type -> T4 GPU**, and run Section `1.2`.
  3. The setup cell automatically clones this repository, mounts Google Drive, verifies the ZIP exists, extracts it to `/content/fer_data/`, auto-detects the shallowest directory containing both `train/` and `validation/`, sets `DEEPFER_DATA_DIR`, and validates all 7 emotion folders.
  4. Alternatively, set `os.environ["DEEPFER_DATA_DIR"] = "/path/to/images"` before running Section `1.2`.
- **Expected Dataset Structure**:
  ```text
  images/
    train/        # angry, disgust, fear, happy, neutral, sad, surprise
    validation/   # angry, disgust, fear, happy, neutral, sad, surprise
  ```
- **Demo Video**: TBD (add link after recording).
