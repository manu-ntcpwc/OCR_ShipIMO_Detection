from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from src.config import settings
from src.utils.logging import setup_logger

LOGGER = setup_logger("ocr.yolo.train")
_ALLOWED_MODEL_EXTS = {".pt", ".yaml", ".yml"}
_ALLOWED_DATA_EXTS = {".yaml", ".yml"}
_MAX_EPOCHS = 10_000
_MAX_IMGSZ = 4_096
_MAX_BATCH = 2_048


def _resolve_existing_file(path_like: str | Path, allowed_exts: set[str], label: str) -> Path:
    path = Path(path_like).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    if path.suffix.lower() not in allowed_exts:
        raise ValueError(f"Unsupported {label} extension: {path.suffix}")
    return path


def _resolve_dir(path_like: str | Path) -> Path:
    return Path(path_like).expanduser().resolve()


def _validate_positive_int(name: str, value: int, *, min_value: int = 1, max_value: int | None = None) -> int:
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}")
    return value


def _validate_fraction(name: str, value: float) -> float:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0]")
    return value


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 model with validated inputs.")
    parser.add_argument("--data", required=True, help="Path to YOLO dataset YAML file.")
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Path to a YOLOv8 model (.pt/.yaml), e.g., yolov8n.pt.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (1-10000).")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size in pixels (32-4096).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (1-2048).")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers (0-64).")
    parser.add_argument("--device", default=settings.YOLO_DEVICE, help='Device id, e.g. "cpu", "0", or "0,1".')
    parser.add_argument("--project", default=str(settings.OUTPUT_DIR / "yolo_train"), help="Output project directory.")
    parser.add_argument("--name", default="exp", help="Experiment name.")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience (0-10000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--cache", action="store_true", help="Enable dataset caching for faster training.")
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision training.")
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic training behavior.")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic in final N epochs.")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="HSV saturation augmentation gain [0,1].")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="HSV value augmentation gain [0,1].")
    parser.add_argument("--degrees", type=float, default=0.0, help="Rotation augmentation degrees.")
    parser.add_argument("--translate", type=float, default=0.1, help="Translation augmentation gain [0,1].")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation gain [0,1].")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability [0,1].")
    parser.add_argument("--save-json", action="store_true", help="Also emit COCO-format JSON metrics if supported.")
    return parser.parse_args(argv)


def _build_train_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    epochs = _validate_positive_int("epochs", args.epochs, min_value=1, max_value=_MAX_EPOCHS)
    imgsz = _validate_positive_int("imgsz", args.imgsz, min_value=32, max_value=_MAX_IMGSZ)
    batch = _validate_positive_int("batch", args.batch, min_value=1, max_value=_MAX_BATCH)
    workers = _validate_positive_int("workers", args.workers, min_value=0, max_value=64)
    patience = _validate_positive_int("patience", args.patience, min_value=0, max_value=_MAX_EPOCHS)
    close_mosaic = _validate_positive_int("close_mosaic", args.close_mosaic, min_value=0, max_value=_MAX_EPOCHS)
    _validate_fraction("hsv_s", args.hsv_s)
    _validate_fraction("hsv_v", args.hsv_v)
    _validate_fraction("translate", args.translate)
    _validate_fraction("scale", args.scale)
    _validate_fraction("fliplr", args.fliplr)

    return {
        "data": str(_resolve_existing_file(args.data, _ALLOWED_DATA_EXTS, "dataset config")),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "device": args.device,
        "project": str(_resolve_dir(args.project)),
        "name": str(args.name),
        "patience": patience,
        "seed": int(args.seed),
        "cache": bool(args.cache),
        "amp": bool(args.amp),
        "deterministic": bool(args.deterministic),
        "close_mosaic": close_mosaic,
        "hsv_s": float(args.hsv_s),
        "hsv_v": float(args.hsv_v),
        "degrees": float(args.degrees),
        "translate": float(args.translate),
        "scale": float(args.scale),
        "fliplr": float(args.fliplr),
        "save_json": bool(args.save_json),
    }


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        model_path = _resolve_existing_file(args.model, _ALLOWED_MODEL_EXTS, "model")
        train_kwargs = _build_train_kwargs(args)

        LOGGER.info("Loading YOLO model from %s", model_path)
        model = YOLO(str(model_path))
        LOGGER.info("Starting YOLO training with args: %s", json.dumps(train_kwargs, indent=2))

        results = model.train(**train_kwargs)
        save_dir = getattr(results, "save_dir", None)
        if save_dir is not None:
            LOGGER.info("Training completed. Artifacts saved to %s", save_dir)
            print(f"Training completed. Artifacts saved to: {save_dir}")
        else:
            LOGGER.info("Training completed.")
            print("Training completed.")
    except Exception as exc:
        LOGGER.exception("YOLO training failed")
        print(f"YOLO training failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
