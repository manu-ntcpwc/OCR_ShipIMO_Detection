import sys
import json
import time
import datetime
from pathlib import Path
from typing import Any, Dict


import easyocr


from src.config import settings


_reader = None


def get_reader() -> easyocr.Reader:
    global _reader 
    if _reader is None:
        _reader = easyocr.Reader(
            settings.EASYOCR_LANG_LIST,
            gpu = settings.GPU_ENABLED,
        )
    return _reader


def run_ocr_on_image(image_path: Path) -> Dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    reader = get_reader()
    start = time.time()

    results = reader.readtext(
        str(image_path),
        allowlist=settings.ALLOWLIST,
        detail = 1,
    )

    runtime_ms = (time.time() - start) * 1000.0
    timestamp = datetime.datetime.utcnow().isoformat() + "Z"
    image_id = image_path.name


    detections = []
    for bbox, text, conf in results:
        try:
            conf_val = float(conf)
        except (TypeError, ValueError):
            continue

        if conf_val < settings.MIN_CONFIDENCE:
            continue

        detections.append({
            "text": text, 
            "confidence": conf_val,
            "bbox": bbox,
            "image_id": image_id,
            "timestamp_utc": timestamp,
        })

    output: Dict[str, Any] = {
        "image_id": image_id,
        "timestamp_utc": timestamp,
        "runtime_ms": runtime_ms,
        "model_langs": settings.EASYOCR_LANG_LIST,
        "allowlist_used": settings.ALLOWLIST,
        "detections": detections,
    }

    return output

def save_prediction_json(image_path: Path, payload: Dict[str, Any]) -> Path:
    predictions_dir = settings.OUTPUT_DIR / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok = True)
    
    out_path = predictions_dir / f"{image_path.stem}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return out_path

def main(argv=None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print("Usage: python -m src.inference.easyocr_runner <image_path>")
        sys.exit(1)

    image_path = Path(argv[0]).resolve()
    try:
        payload = run_ocr_on_image(image_path)
        out_path = save_prediction_json(image_path, payload)
        print(f"Saved OCR predictions to: {out_path}")
    except Exception as exc:
        print(f"Error running OCR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

