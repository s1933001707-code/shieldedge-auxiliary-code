from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def ensure_parent(path: str) -> None:
    parent = Path(path).expanduser().resolve().parent
    parent.mkdir(parents=True, exist_ok=True)


def load_yolo_models(teacher_weights: str, edge_weights: str, device: str):
    device = resolve_device(device)
    teacher_model = YOLO(teacher_weights).to(device)
    edge_model = YOLO(edge_weights).to(device)
    return teacher_model, edge_model, device


def jpeg_size_kb(frame: np.ndarray, quality: int, resize_dim: Optional[Tuple[int, int]] = None) -> float:
    if resize_dim is not None:
        frame = cv2.resize(frame, resize_dim)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return 0.0
    return len(encoded) / 1024.0


def compressed_restored_frame(frame: np.ndarray, quality: int, resize_dim: Tuple[int, int], restore_dim: Tuple[int, int]):
    small = cv2.resize(frame, resize_dim)
    ok, encoded = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return cv2.resize(small, restore_dim)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.resize(decoded, restore_dim)


def iou_recall_accuracy(teacher_boxes, candidate_boxes, iou_threshold: float = 0.45) -> float:
    if len(teacher_boxes) == 0 and len(candidate_boxes) == 0:
        return 1.0
    if len(teacher_boxes) == 0 or len(candidate_boxes) == 0:
        return 0.0
    ious = box_iou(teacher_boxes.xyxy.cpu(), candidate_boxes.xyxy.cpu())
    max_ious, _ = ious.max(dim=1)
    return float((max_ious > iou_threshold).sum().item() / len(teacher_boxes.xyxy))


def iter_images(directory: str, suffixes: Sequence[str] = (".jpg", ".jpeg", ".png")) -> Iterable[Path]:
    path = Path(directory)
    files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in suffixes]
    return sorted(files, key=lambda p: p.name)
