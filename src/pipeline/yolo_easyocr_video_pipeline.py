from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import settings
from src.detection.yolo_runner import (
    Detection,
    detect_text_regions_in_frame,
    load_yolo_model,
)
from src.inference.easyocr_runner import get_reader
from src.utils.logging import setup_logger

LOGGER = setup_logger("ocr.pipeline.yolo_easyocr_video")

_YOLO_MODEL = None


def _parse_video_source(raw: str) -> int | str:
    value = str(raw).strip()
    return int(value) if value.isdigit() else value


def _get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        _YOLO_MODEL = load_yolo_model(settings.YOLO_WEIGHTS_PATH, settings.YOLO_DEVICE)
    return _YOLO_MODEL


def _safe_crop(image: np.ndarray, bbox_xyxy: list[float]) -> np.ndarray | None:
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

    return {"text": best_text, "confidence": float(best_conf)}


def _make_output_paths(video_source: int | str) -> tuple[Path, Path]:
    out_dir = settings.OUTPUT_DIR / settings.VIDEO_PIPELINE_OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    source_name = f"cam_{video_source}" if isinstance(video_source, int) else Path(video_source).stem
    jsonl_path = out_dir / f"{source_name}.{run_id}.yolo_easyocr_video.jsonl"
    summary_path = out_dir / f"{source_name}.{run_id}.summary.json"
    return jsonl_path, summary_path


def _utc_now_iso() -> str:
    return datetime.datetime.utcnow().isoformat() + "Z"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO + EasyOCR on a video/webcam and output per-frame JSONL."
    )
    parser.add_argument(
        "--source",
        default=settings.VIDEO_SOURCE,
        help="Webcam index or path to video file (defaults to OCR_VIDEO_SOURCE).",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=settings.FRAME_SAMPLING_RATE,
        help="Process every Nth frame (>=1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional max processed frames (0 means no limit).",
    )
    return parser.parse_args(argv)


def run_yolo_easyocr_on_video(
    raw_source: str,
    sampling_rate: int,
    max_frames: int,
) -> tuple[Path, Path]:
    source = _parse_video_source(raw_source)
    if sampling_rate < 1:
        raise ValueError("sampling_rate must be >= 1")
    if max_frames < 0:
        raise ValueError("max_frames must be >= 0")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    yolo_model = _get_yolo_model()
    jsonl_path, summary_path = _make_output_paths(source)

    frames_read = 0
    frames_processed = 0
    frames_skipped = 0
    total_pipeline_ms = 0.0
    total_regions = 0

    wall_start = time.perf_counter()
    try:
        with jsonl_path.open("w", encoding="utf-8") as stream_file:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frames_read += 1

                if frames_read % sampling_rate != 0:
                    frames_skipped += 1
                    continue

                started = time.perf_counter()
                detections: list[Detection] = detect_text_regions_in_frame(
                    model=yolo_model,
                    frame_bgr=frame_bgr,
                    conf_thres=settings.YOLO_CONF_THRES,
                    iou_thres=settings.YOLO_IOU_THRES,
                    max_det=settings.YOLO_MAX_DET,
                    device=settings.YOLO_DEVICE,
                )
                detections = sorted(detections, key=lambda d: (d.bbox_xyxy[1], d.bbox_xyxy[0]))

                regions: list[dict[str, Any]] = []
                frame_text_parts: list[str] = []
                for idx, det in enumerate(detections, start=1):
                    crop = _safe_crop(frame_bgr, det.bbox_xyxy)
                    ocr_result = _run_easyocr_on_crop(crop) if crop is not None else None
                    region_payload = {
                        "region_index": idx,
                        "detection": {
                            "class_id": det.class_id,
                            "class_name": det.class_name,
                            "confidence": det.confidence,
                            "bbox_xyxy": det.bbox_xyxy,
                        },
                        "ocr": ocr_result,
                    }
                    regions.append(region_payload)
                    if ocr_result and ocr_result.get("text"):
                        frame_text_parts.append(ocr_result["text"])

                runtime_ms = (time.perf_counter() - started) * 1000.0
                total_pipeline_ms += runtime_ms
                total_regions += len(regions)
                frames_processed += 1

                frame_payload: dict[str, Any] = {
                    "timestamp_utc": _utc_now_iso(),
                    "video_source": str(source),
                    "frame_index": frames_read,
                    "sampling_rate": sampling_rate,
                    "runtime_ms": float(runtime_ms),
                    "pipeline": "yolo_easyocr_video",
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
                    "text": " ".join(frame_text_parts).strip(),
                    "regions": regions,
                }
                stream_file.write(json.dumps(frame_payload, ensure_ascii=False) + "\n")

                if max_frames > 0 and frames_processed >= max_frames:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    elapsed_s = max(time.perf_counter() - wall_start, 1e-9)
    avg_ms = total_pipeline_ms / frames_processed if frames_processed else 0.0
    effective_fps = frames_processed / elapsed_s
    avg_regions = total_regions / frames_processed if frames_processed else 0.0

    summary: dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "video_source": str(source),
        "jsonl_output": str(jsonl_path),
        "frames_read": frames_read,
        "frames_processed": frames_processed,
        "frames_skipped": frames_skipped,
        "elapsed_seconds": float(elapsed_s),
        "avg_pipeline_ms_per_processed_frame": float(avg_ms),
        "effective_processed_fps": float(effective_fps),
        "avg_regions_per_processed_frame": float(avg_regions),
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)

    LOGGER.info("Saved frame predictions to %s", jsonl_path)
    LOGGER.info("Saved run summary to %s", summary_path)
    LOGGER.info(
        "Frames read=%d processed=%d skipped=%d effective_fps=%.2f avg_ms=%.2f",
        frames_read,
        frames_processed,
        frames_skipped,
        effective_fps,
        avg_ms,
    )
    return jsonl_path, summary_path


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        jsonl_path, summary_path = run_yolo_easyocr_on_video(
            raw_source=args.source,
            sampling_rate=args.sampling_rate,
            max_frames=args.max_frames,
        )
        print(f"Saved frame-level output to: {jsonl_path}")
        print(f"Saved summary output to: {summary_path}")
    except Exception as exc:
        LOGGER.exception("YOLO+EasyOCR video pipeline failed.")
        print(f"YOLO+EasyOCR video pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
