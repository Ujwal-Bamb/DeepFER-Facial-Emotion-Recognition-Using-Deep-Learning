"""Configuration schema and loader for DeepFER."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

# Canonical class ordering matching alphabetical folder names in FER datasets.
EMOTION_CLASSES: Tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(EMOTION_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(EMOTION_CLASSES)}


@dataclass
class TrainConfig:
    """Typed training configuration loaded from YAML and environment overrides."""

    data_dir: str = "../images"
    output_dir: str = "outputs"
    img_size: int = 48
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    patience: int = 7
    use_class_weights: bool = True
    model_name: str = "custom_cnn"
    pretrained: bool = False
    num_workers: int = 0
    in_channels: int = 1
    dropout: float = 0.3
    classes: Tuple[str, ...] = field(default_factory=lambda: EMOTION_CLASSES)

    def resolved_data_dir(self, base_dir: Path | None = None) -> Path:
        """Resolve data_dir relative to base_dir when it is a relative path."""
        path = Path(self.data_dir)
        if not path.is_absolute() and base_dir is not None:
            path = (base_dir / path).resolve()
        return path


def load_config(
    config_path: str | Path | None = None,
    env_var: str = "DEEPFER_DATA_DIR",
) -> TrainConfig:
    """Load TrainConfig from a YAML file with optional environment override.

    If DEEPFER_DATA_DIR (or env_var) is set, it overrides data_dir from YAML.
    """
    raw: Dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping in config file: {path}")
        raw = loaded

    valid_fields = {
        "data_dir",
        "output_dir",
        "img_size",
        "batch_size",
        "epochs",
        "lr",
        "weight_decay",
        "seed",
        "patience",
        "use_class_weights",
        "model_name",
        "pretrained",
        "num_workers",
        "in_channels",
        "dropout",
    }
    kwargs = {k: v for k, v in raw.items() if k in valid_fields}

    env_data_dir = os.environ.get(env_var)
    if env_data_dir:
        kwargs["data_dir"] = env_data_dir

    return TrainConfig(**kwargs)
