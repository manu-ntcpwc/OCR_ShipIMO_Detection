from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

from src.config import settings
from src.detection.yolo_runner import detect_text_regions, load_yolo_model
from src.utils.logging import setup_logger

LOGGER = setup_logger("ocr.yolo.infer")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO detector on a single image.")
    parser.add_argument("image_path", help="Path to image file")
    parser.add_argument(
        "--weights",
        default=None,
        help="Override YOLO weights path (defaults to settings.YOLO_WEIGHTS_PATH)",
    )
    parser.add_argument("--conf", type=float, default=settings.YOLO_CONF_THRES)
    parser.add_argument("--iou", type=float, default=settings.YOLO_IOU_THRES)
    parser.add_argument("--max-det", type=int, default=settings.YOLO_MAX_DET)
    parser.add_argument("--device", default=settings.YOLO_DEVICE)
    return parser.parse_args(argv)


def _save_detection_json(image_path: Path, payload: dict[str, Any]) -> Path:
    out_dir = settings.OUTPUT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}.yolo_detection.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    image_path = Path(args.image_path).resolve()
    weights_path = (
        Path(args.weights).resolve() if args.weights else settings.YOLO_WEIGHTS_PATH
    )
    try:
        model = load_yolo_model(weights_path=weights_path, device=args.device)
        detections = detect_text_regions(
            model=model,
            image_path=image_path,
            conf_thres=args.conf,
            iou_thres=args.iou,
            max_det=args.max_det,
            device=args.device,
        )
        payload = {
            "image_id": image_path.name,
            "image_path": str(image_path),
            "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
            "detector": {
                "weights_path": str(weights_path),
                "conf_thres": args.conf,
                "iou_thres": args.iou,
                "max_det": args.max_det,
                "device": args.device,
            },
            "detections": [
                {
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "confidence": d.confidence,
                    "bbox_xyxy": d.bbox_xyxy,
                }
                for d in detections
            ],
        }
        out_path = _save_detection_json(image_path=image_path, payload=payload)
        LOGGER.info("Saved YOLO detection output to %s", out_path)
        print(f"Saved YOLO detections to: {out_path}")
    except Exception as exc:
        LOGGER.exception("YOLO inference failed for image: %s", image_path)
        print(f"YOLO inference failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
