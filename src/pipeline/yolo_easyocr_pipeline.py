from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from src.config import settings
from src.detection.yolo_runner import Detection, detect_text_regions, load_yolo_model
from src.inference.easyocr_runner import get_reader
from src.utils.logging import setup_logger

LOGGER = setup_logger("ocr.pipeline.yolo_easyocr")

_ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_YOLO_MODEL = None


def _validate_image_path(image_path: Path) -> Path:
    path = image_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in _ALLOWED_IMAGE_EXTS:
        raise ValueError(f"Unsupported image extension: {path.suffix}")
    return path


def _get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        _YOLO_MODEL = load_yolo_model(settings.YOLO_WEIGHTS_PATH, settings.YOLO_DEVICE)
    return _YOLO_MODEL


def _safe_crop(image: np.ndarray, bbox_xyxy: List[float]) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy

    ix1 = max(0, min(int(round(x1)), w - 1))
    iy1 = max(0, min(int(round(y1)), h - 1))
    ix2 = max(0, min(int(round(x2)), w))
    iy2 = max(0, min(int(round(y2)), h))

    if ix2 <= ix1 or iy2 <= iy1:
        return None

    return image[iy1:iy2, ix1:ix2].copy()


def _run_easyocr_on_crop(crop_bgr: np.ndarray) -> dict[str, Any] | None:
    if crop_bgr.size == 0:
        return None

    reader = get_reader()
    # EasyOCR accepts numpy images; OpenCV gives BGR, convert to RGB.
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    results = reader.readtext(
        crop_rgb,
        allowlist=settings.ALLOWLIST,
        detail=1,
    )

    best_text = ""
    best_conf = 0.0

    for _, text, conf in results:
        try:
            conf_val = float(conf)
        except (TypeError, ValueError):
            continue
        if conf_val > best_conf:
            best_conf = conf_val
            best_text = str(text).strip()

    if best_conf < settings.MIN_CONFIDENCE:
        return None

    return {
        "text": best_text,
        "confidence": float(best_conf),
    }


def run_yolo_easyocr_on_image(image_path: Path) -> Dict[str, Any]:
    start = time.time()
    safe_image = _validate_image_path(image_path)

    image_bgr = cv2.imread(str(safe_image))
    if image_bgr is None:
        raise ValueError(f"Failed to decode image: {safe_image}")

    yolo_model = _get_yolo_model()
    detections: list[Detection] = detect_text_regions(
        model=yolo_model,
        image_path=safe_image,
        conf_thres=settings.YOLO_CONF_THRES,
        iou_thres=settings.YOLO_IOU_THRES,
        max_det=settings.YOLO_MAX_DET,
        device=settings.YOLO_DEVICE,
    )

    # Stable ordering for deterministic output
    detections = sorted(detections, key=lambda d: (d.bbox_xyxy[1], d.bbox_xyxy[0]))

    regions: list[dict[str, Any]] = []
    full_text_parts: list[str] = []

    for idx, det in enumerate(detections, start=1):
        crop = _safe_crop(image_bgr, det.bbox_xyxy)
        ocr_result = _run_easyocr_on_crop(crop) if crop is not None else None

        region = {
            "region_index": idx,
            "detection": {
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": det.confidence,
                "bbox_xyxy": det.bbox_xyxy,
            },
            "ocr": ocr_result,
        }
        regions.append(region)

        if ocr_result and ocr_result.get("text"):
            full_text_parts.append(ocr_result["text"])

    runtime_ms = (time.time() - start) * 1000.0
    timestamp = datetime.datetime.utcnow().isoformat() + "Z"

    return {
        "image_id": safe_image.name,
        "image_path": str(safe_image),
        "timestamp_utc": timestamp,
        "runtime_ms": float(runtime_ms),
        "pipeline": "yolo_easyocr",
        "model_langs": settings.EASYOCR_LANG_LIST,
        "allowlist_used": settings.ALLOWLIST,
        "detector": {
            "weights_path": str(settings.YOLO_WEIGHTS_PATH),
            "conf_thres": settings.YOLO_CONF_THRES,
            "iou_thres": settings.YOLO_IOU_THRES,
            "max_det": settings.YOLO_MAX_DET,
            "device": settings.YOLO_DEVICE,
        },
        "region_count": len(regions),
        "text": " ".join(full_text_parts).strip(),
        "regions": regions,
    }


def save_pipeline_json(image_path: Path, payload: Dict[str, Any]) -> Path:
    out_dir = settings.OUTPUT_DIR / settings.PIPELINE_OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}.yolo_easyocr.json"

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return out_path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO + EasyOCR pipeline on a single image."
    )
    parser.add_argument("image_path", type=str, help="Path to input image")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    image_path = Path(args.image_path).resolve()
    try:
        payload = run_yolo_easyocr_on_image(image_path)
        out_path = save_pipeline_json(image_path, payload)
        LOGGER.info("Saved YOLO+EasyOCR output to %s", out_path)
        print(f"Saved YOLO+EasyOCR output to: {out_path}")
    except Exception as exc:
        LOGGER.exception("Pipeline failed for image: %s", image_path)
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()