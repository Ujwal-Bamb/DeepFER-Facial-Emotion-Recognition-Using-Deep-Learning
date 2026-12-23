"""Unit tests for DeepFER configuration, model shapes, and leakage checks."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CLASS_TO_IDX, EMOTION_CLASSES, IDX_TO_CLASS, load_config
from src.data.dataset import compute_class_weights
from src.data.transforms import verify_no_hash_overlap
from src.evaluation.metrics import compute_classification_metrics
from src.inference.realtime_demo import ProbabilitySmoother
from src.models.custom_cnn import CustomEmotionCNN


def test_label_map_count_and_bijection() -> None:
    assert len(EMOTION_CLASSES) == 7
    assert len(CLASS_TO_IDX) == 7
    assert len(IDX_TO_CLASS) == 7
    assert set(CLASS_TO_IDX.values()) == set(range(7))
    for name, idx in CLASS_TO_IDX.items():
        assert IDX_TO_CLASS[idx] == name


def test_custom_cnn_forward_shape_grayscale() -> None:
    model = CustomEmotionCNN(num_classes=len(EMOTION_CLASSES), in_channels=1)
    model.eval()
    batch = torch.randn(4, 1, 48, 48)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (4, 7)


def test_custom_cnn_forward_shape_rgb() -> None:
    model = CustomEmotionCNN(num_classes=len(EMOTION_CLASSES), in_channels=3)
    model.eval()
    batch = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2, 7)


def test_verify_no_hash_overlap_passes_when_disjoint() -> None:
    train_hashes = {"aaa111", "bbb222", "ccc333"}
    val_hashes = {"ddd444", "eee555"}
    overlap = verify_no_hash_overlap(train_hashes, val_hashes)
    assert overlap == set()


def test_verify_no_hash_overlap_raises_on_leakage() -> None:
    train_hashes = {"aaa111", "shared_hash"}
    val_hashes = {"shared_hash", "ddd444"}
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_no_hash_overlap(train_hashes, val_hashes)


def test_verify_no_hash_overlap_non_raising_mode() -> None:
    overlap = verify_no_hash_overlap({"h1", "h2"}, {"h2", "h3"}, raise_on_overlap=False)
    assert overlap == {"h2"}


def test_class_weights_inverse_frequency() -> None:
    targets = [0, 0, 0, 0, 1, 1, 2]
    weights = compute_class_weights(targets, num_classes=3)
    assert weights.shape == (3,)
    assert weights[2] > weights[1] > weights[0]


def test_metrics_computation_structure() -> None:
    y_true = [0, 1, 2, 3, 4, 5, 6]
    y_pred = [0, 1, 2, 3, 4, 5, 6]
    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert len(metrics["confusion_matrix"]) == 7


def test_probability_smoother_average() -> None:
    smoother = ProbabilitySmoother(window_size=2)
    out1 = smoother.update([1.0, 0.0])
    out2 = smoother.update([0.0, 1.0])
    assert out1.tolist() == pytest.approx([1.0, 0.0])
    assert out2.tolist() == pytest.approx([0.5, 0.5])


def test_load_config_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    cfg_file = tmp_path / "train.yaml"
    cfg_file.write_text("data_dir: '../images'\nepochs: 12\n", encoding="utf-8")
    monkeypatch.setenv("DEEPFER_DATA_DIR", "/custom/drive/path")
    cfg = load_config(cfg_file)
    assert cfg.data_dir == "/custom/drive/path"
    assert cfg.epochs == 12


def test_mobilenet_v2_forward_and_freeze() -> None:
    pytest.importorskip("torchvision")
    from src.models.transfer_model import build_transfer_model, freeze_backbone, unfreeze_all

    model = build_transfer_model(
        backbone_name="mobilenet_v2",
        num_classes=len(EMOTION_CLASSES),
        pretrained=False,
        in_channels=3,
        freeze_features=True,
    )
    model.eval()
    batch = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2, 7)

    trainable_frozen = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable_frozen
    assert all(n.startswith("classifier.") for n in trainable_frozen)

    unfreeze_all(model)
    assert all(p.requires_grad for p in model.parameters())


def test_gradcam_on_custom_cnn() -> None:
    from src.evaluation.gradcam import GradCAM

    model = CustomEmotionCNN(num_classes=len(EMOTION_CLASSES), in_channels=1)
    cam = GradCAM(model, model.features[-1])
    try:
        x = torch.randn(1, 1, 48, 48)
        heatmap, pred_cls = cam.generate(x)
    finally:
        cam.close()
    assert heatmap.shape == (48, 48)
    assert 0 <= pred_cls < 7
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0
