import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import cv2

from src.config import settings
from src.inference.easyocr_runner import get_reader


def parse_video_source(raw: str) -> Union[int, str]:
    """Return webcam index int when numeric, otherwise file path string."""
    value = str(raw).strip()
    return int(value) if value.isdigit() else value


def utc_now_iso() -> str:
    return datetime.datetime.utcnow().isoformat() + "Z"


def filter_detections(
    results: List[Tuple[Any, Any, Any]],
    min_confidence: float,
) -> List[Dict[str, Any]]:
    detections: List[Dict[str, Any]] = []

    for item in results:
        if len(item) != 3:
            continue

        bbox, text, conf = item
        try:
            conf_val = float(conf)
        except (TypeError, ValueError):
            continue

        if conf_val < min_confidence:
            continue

        detections.append(
            {
                "text": str(text),
                "confidence": conf_val,
                "bbox": bbox,
            }
        )

    return detections


def make_output_file() -> Path:
    out_dir = settings.OUTPUT_DIR / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    return out_dir / f"stream_{run_id}.jsonl"


def run_video_ocr() -> Path:
    source = parse_video_source(settings.VIDEO_SOURCE)
    sampling_rate = max(1, int(settings.FRAME_SAMPLING_RATE))

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    reader = get_reader()
    out_path = make_output_file()

    frame_index = 0
    processed_frames = 0
    skipped_frames = 0
    total_ocr_ms = 0.0
    wall_start = time.perf_counter()

    try:
        with out_path.open("a", encoding="utf-8") as f:
            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                frame_index += 1
                if frame_index % sampling_rate != 0:
                    skipped_frames += 1
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                t0 = time.perf_counter()
                results = reader.readtext(
                    frame_rgb,
                    allowlist=settings.ALLOWLIST,
                    detail=1,
                )

                ocr_ms = (time.perf_counter() - t0) * 1000.0
                total_ocr_ms += ocr_ms
                processed_frames += 1

                payload: Dict[str, Any] = {
                    "timestamp_utc": utc_now_iso(),
                    "video_source": str(source),
                    "frame_index": frame_index,
                    "sampling_rate": sampling_rate,
                    "runtime_ms": ocr_ms,
                    "model_langs": settings.EASYOCR_LANG_LIST,
                    "allowlist_used": settings.ALLOWLIST,
                    "detections": filter_detections(
                        results, min_confidence=settings.MIN_CONFIDENCE
                    ),
                }
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    elapsed_s = max(time.perf_counter() - wall_start, 1e-9)
    avg_ocr_ms = total_ocr_ms / processed_frames if processed_frames else 0.0
    effective_fps = processed_frames / elapsed_s

    print(f"Saved stream predictions to: {out_path}")
    print(f"Frames read: {frame_index}")
    print(f"Frames processed: {processed_frames}")
    print(f"Frames skipped: {skipped_frames}")
    print(f"Average OCR ms/frame: {avg_ocr_ms:.2f}")
    print(f"Effective processed FPS: {effective_fps:.2f}")

    return out_path


def main() -> None:
    try:
        run_video_ocr()
    except Exception as exc:
        print(f"Error running video OCR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()