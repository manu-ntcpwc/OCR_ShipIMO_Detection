import csv
import json
import sys
import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from src.config import settings
from src.inference.easyocr_runner import run_ocr_on_image
from src.evaluation.metrics import score_sample, normalize_text
from src.utils.logging import setup_logger


def parse_args(argv: List[str]) -> Path:
    if len(argv) < 1:
        raise ValueError(
            "Usage: python -m src.evaluation.benchmark_easyocr <manifest_csv_path>"
        )
    return Path(argv[0]).resolve()


def validate_image_path(path_str: str, base_dir: Path) -> Path:
    raw = Path(path_str)
    image_path = raw if raw.is_absolute() else (base_dir / raw)
    image_path = image_path.resolve()

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Basic extension check
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise ValueError(f"Unsupported image extension: {image_path.suffix}")

    return image_path


def join_prediction_text(payload: Dict[str, Any]) -> str:
    detections = payload.get("detections", [])
    if not detections:
        return ""
    # left-to-right top-to-bottom order is optional; for now simple confidence sort
    detections_sorted = sorted(
        detections,
        key=lambda d: float(d.get("confidence", 0.0)),
        reverse=True,
    )
    # combine all detections (for single-token images this is usually one item)
    return " ".join(str(d.get("text", "")).strip() for d in detections_sorted).strip()


def benchmark(manifest_path: Path) -> Dict[str, Any]:
    metrics_dir = settings.OUTPUT_DIR / "metrics"
    logs_dir = settings.OUTPUT_DIR / "logs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    logger = setup_logger(
        name="ocr.benchmark",
        log_file=logs_dir / f"benchmark_easyocr_{run_id}.log",
    )

    rows: List[Dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image_path", "ground_truth"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Manifest must contain columns: {required}. Found: {reader.fieldnames}"
            )
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError("Manifest is empty.")

    base_dir = manifest_path.parent
    per_sample: List[Dict[str, Any]] = []

    logger.info("Starting benchmark. samples=%d", len(rows))

    for idx, row in enumerate(rows, start=1):
        image_path = validate_image_path(row["image_path"], base_dir)
        ground_truth = str(row["ground_truth"])

        payload = run_ocr_on_image(image_path)
        pred_text = join_prediction_text(payload)
        runtime_ms = float(payload.get("runtime_ms", 0.0))

        sample_scores = score_sample(pred_text, ground_truth, runtime_ms)
        sample_result = {
            "sample_index": idx,
            "image_path": str(image_path),
            "ground_truth": ground_truth,
            "ground_truth_normalized": normalize_text(ground_truth),
            "prediction": pred_text,
            "prediction_normalized": normalize_text(pred_text),
            "detections_count": len(payload.get("detections", [])),
            **sample_scores,
        }
        per_sample.append(sample_result)

        logger.info(
            "sample=%d exact=%d cer=%.4f runtime_ms=%.2f image=%s",
            idx,
            sample_scores["exact_match"],
            sample_scores["char_error_rate"],
            sample_scores["runtime_ms"],
            image_path.name,
        )

    summary = {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "sample_count": len(per_sample),
        "exact_match_rate": mean(s["exact_match"] for s in per_sample),
        "mean_edit_distance": mean(s["edit_distance"] for s in per_sample),
        "mean_char_error_rate": mean(s["char_error_rate"] for s in per_sample),
        "mean_runtime_ms": mean(s["runtime_ms"] for s in per_sample),
        "min_runtime_ms": min(s["runtime_ms"] for s in per_sample),
        "max_runtime_ms": max(s["runtime_ms"] for s in per_sample),
    }

    output_payload = {
        "summary": summary,
        "per_sample": per_sample,
    }

    out_path = metrics_dir / f"benchmark_easyocr_{run_id}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    logger.info("Benchmark complete. output=%s", out_path)
    return output_payload


def main(argv: List[str] = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    try:
        manifest_path = parse_args(argv)
        benchmark(manifest_path)
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()