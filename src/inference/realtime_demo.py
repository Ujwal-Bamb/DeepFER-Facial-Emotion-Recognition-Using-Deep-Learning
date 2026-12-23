"""Real-time facial emotion recognition CLI/webcam demo.

Features:
- Haar cascade face detection
- ROI crop with configurable padding
- Rolling-average probability smoothing across recent frames
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Deque, Sequence, Tuple

import numpy as np
import torch

from src.config import EMOTION_CLASSES
from src.models.custom_cnn import CustomEmotionCNN
from src.models.transfer_model import build_transfer_model


class ProbabilitySmoother:
    """Rolling average smoother over class probability vectors."""

    def __init__(self, window_size: int = 8) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self.window_size = window_size
        self._buffer: Deque[np.ndarray] = deque(maxlen=window_size)

    def update(self, probs: np.ndarray) -> np.ndarray:
        """Append a probability vector and return the smoothed average."""
        vec = np.asarray(probs, dtype=np.float32)
        self._buffer.append(vec)
        return np.mean(np.stack(list(self._buffer), axis=0), axis=0)

    def reset(self) -> None:
        self._buffer.clear()


def crop_face_with_padding(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    padding_ratio: float = 0.15,
) -> np.ndarray:
    """Crop a face ROI (x, y, w, h) with boundary-clamped padding."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = box
    pad_w = int(round(w * padding_ratio))
    pad_h = int(round(h * padding_ratio))

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(w_img, x + w + pad_w)
    y2 = min(h_img, y + h + pad_h)
    return frame[y1:y2, x1:x2]


def preprocess_roi(
    roi: np.ndarray,
    img_size: int = 48,
    in_channels: int = 1,
) -> torch.Tensor:
    """Convert an OpenCV BGR ROI array into a normalized NCHW tensor."""
    import cv2

    if in_channels == 1:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        resized = cv2.resize(gray, (img_size, img_size))
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(arr[np.newaxis, np.newaxis, :, :])
    else:
        # Match FER training preprocessing: convert to grayscale first, then replicate to 3 identical channels.
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        rgb = np.stack([gray] * 3, axis=-1)
        resized = cv2.resize(rgb, (img_size, img_size)).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (resized - mean) / std
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :])
    return tensor


def load_checkpoint_model(
    checkpoint_path: str | Path,
    model_name: str = "custom_cnn",
    in_channels: int = 1,
    device: torch.device | None = None,
) -> Tuple[torch.nn.Module, Sequence[str]]:
    """Load trained weights and class list from a checkpoint file."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=dev)
    classes = tuple(ckpt.get("classes", EMOTION_CLASSES))
    arch = ckpt.get("model_name", model_name)

    if arch.lower() == "custom_cnn":
        model = CustomEmotionCNN(num_classes=len(classes), in_channels=in_channels)
    else:
        model = build_transfer_model(
            backbone_name=arch,
            num_classes=len(classes),
            pretrained=False,
            in_channels=in_channels,
        )
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model, classes


def run_webcam_demo(
    checkpoint_path: str | Path,
    camera_index: int = 0,
    model_name: str = "custom_cnn",
    img_size: int = 48,
    in_channels: int = 1,
    padding_ratio: float = 0.15,
    smooth_window: int = 8,
) -> None:
    """Run real-time emotion inference on a webcam stream. Press 'q' to quit."""
    import cv2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_checkpoint_model(
        checkpoint_path,
        model_name=model_name,
        in_channels=in_channels,
        device=device,
    )

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    smoother = ProbabilitySmoother(window_size=smooth_window)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(48, 48),
            )

            if len(faces) == 0:
                smoother.reset()
            else:
                # Track the largest detected face for stable smoothing.
                box = max(faces, key=lambda b: b[2] * b[3])
                x, y, w, h = [int(v) for v in box]
                roi = crop_face_with_padding(frame, (x, y, w, h), padding_ratio)
                inp = preprocess_roi(roi, img_size=img_size, in_channels=in_channels).to(device)

                with torch.no_grad():
                    logits = model(inp)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                smoothed = smoother.update(probs)
                pred_idx = int(np.argmax(smoothed))
                label = classes[pred_idx]
                conf = float(smoothed[pred_idx])

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv2.putText(
                    frame,
                    f"{label}: {conf * 100:.1f}%",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 200, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("DeepFER Real-Time Demo", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DeepFER webcam demo.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained PyTorch checkpoint (.pt).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    parser.add_argument("--model-name", type=str, default="custom_cnn")
    parser.add_argument("--img-size", type=int, default=48)
    parser.add_argument("--in-channels", type=int, default=1)
    parser.add_argument("--padding", type=float, default=0.15)
    parser.add_argument("--smooth-window", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_webcam_demo(
        checkpoint_path=args.checkpoint,
        camera_index=args.camera,
        model_name=args.model_name,
        img_size=args.img_size,
        in_channels=args.in_channels,
        padding_ratio=args.padding,
        smooth_window=args.smooth_window,
    )


if __name__ == "__main__":
    main()
