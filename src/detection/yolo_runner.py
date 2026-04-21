from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from ultralytics import YOLO

from src.utils.logging import setup_logger

LOGGER = setup_logger("ocr.yolo")

_ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


def _validate_image_path(image_path: Path) -> Path:
    path = image_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in _ALLOWED_IMAGE_EXTS:
        raise ValueError(f"Unsupported image extension: {path.suffix}")
    return path


def _validate_weights_path(weights_path: Path) -> Path:
    path = weights_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {path}")
    if path.suffix.lower() not in {".pt", ".onnx"}:
        raise ValueError(f"Unsupported YOLO weights format: {path.suffix}")
    return path


def load_yolo_model(weights_path: Path, device: str | None) -> YOLO:
    safe_weights = _validate_weights_path(weights_path)
    LOGGER.info("Loading YOLO model from %s", safe_weights)
    model = YOLO(str(safe_weights))
    _ = device
    return model


def detect_text_regions(
    model: YOLO,
    image_path: Path,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    device: str | None = None,
) -> List[Detection]:
    safe_image = _validate_image_path(image_path)

    if not (0.0 <= conf_thres <= 1.0):
        raise ValueError("conf_thres must be in [0.0, 1.0]")
    if not (0.0 <= iou_thres <= 1.0):
        raise ValueError("iou_thres must be in [0.0, 1.0]")
    if max_det <= 0:
        raise ValueError("max_det must be > 0")

    results = model.predict(
        source=str(safe_image),
        conf=conf_thres,
        iou=iou_thres,
        max_det=max_det,
        device=device,
        verbose=False,
    )

    if not results:
        return []

    result = results[0]
    names: dict[int, str] = result.names if hasattr(result, "names") else {}
    boxes = result.boxes
    if boxes is None:
        return []

    detections: list[Detection] = []
    for box in boxes:
        xyxy = box.xyxy[0].tolist()
        cls_id = int(box.cls.item()) if box.cls is not None else -1
        conf = float(box.conf.item()) if box.conf is not None else 0.0
        detections.append(
            Detection(
                class_id=cls_id,
                class_name=names.get(cls_id, str(cls_id)),
                confidence=conf,
                bbox_xyxy=[float(v) for v in xyxy],
            )
        )

    return detections


def detect_text_regions_in_frame(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf_thres: float,
    iou_thres: float,
    max_det: int,
    device: str | None = None,
) -> List[Detection]:
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
        raise ValueError("frame_bgr must be a valid numpy array")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must have shape HxWx3 (BGR)")
    if not (0.0 <= conf_thres <= 1.0):
        raise ValueError("conf_thres must be in [0.0, 1.0]")
    if not (0.0 <= iou_thres <= 1.0):
        raise ValueError("iou_thres must be in [0.0, 1.0]")
    if max_det <= 0:
        raise ValueError("max_det must be > 0")

    results = model.predict(
        source=frame_bgr,
        conf=conf_thres,
        iou=iou_thres,
        max_det=max_det,
        device=device,
        verbose=False,
    )

    if not results:
        return []

    result = results[0]
    names: dict[int, str] = result.names if hasattr(result, "names") else {}
    boxes = result.boxes
    if boxes is None:
        return []

    detections: list[Detection] = []
    for box in boxes:
        xyxy = box.xyxy[0].tolist()
        cls_id = int(box.cls.item()) if box.cls is not None else -1
        conf = float(box.conf.item()) if box.conf is not None else 0.0
        detections.append(
            Detection(
                class_id=cls_id,
                class_name=names.get(cls_id, str(cls_id)),
                confidence=conf,
                bbox_xyxy=[float(v) for v in xyxy],
            )
        )

    return detections
