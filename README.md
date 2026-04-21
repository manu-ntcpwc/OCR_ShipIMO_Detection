# OCR Project

Production-minded OCR pipeline with:

- EasyOCR-only inference and benchmark (existing functionality preserved)
- YOLO detector + EasyOCR recognizer pipeline

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and adjust values as needed.

## EasyOCR (existing)

Single image OCR:

```bash
python -m src.inference.easyocr_runner data/input/sample.jpg
```

Benchmark (CSV with `image_path,ground_truth`):

```bash
python -m src.evaluation.benchmark_easyocr data/eval/manifest.csv
```

## YOLO detector + EasyOCR pipeline

Run end-to-end pipeline on one image:

```bash
python -m src.pipeline.yolo_easyocr_pipeline data/input/sample.jpg
```

Output is written to `data/output/predictions/<image>.yolo_easyocr.json`.

## YOLO + EasyOCR on video/webcam

Run frame-level alphanumeric detection on webcam index or video file:

```bash
python -m src.pipeline.yolo_easyocr_video_pipeline --source 0 --sampling-rate 2
```

Optional bounded run (useful for smoke tests):

```bash
python -m src.pipeline.yolo_easyocr_video_pipeline --source data/input/sample.mp4 --sampling-rate 2 --max-frames 100
```

Outputs are written under `data/output/video/`:
- `<source>.<run_id>.yolo_easyocr_video.jsonl` (one JSON object per processed frame)
- `<source>.<run_id>.summary.json` (run-level metrics)

## YOLO detector-only inference

```bash
python -m src.detection.infer_yolo data/input/sample.jpg
```

Output is written to `data/output/predictions/<image>.yolo_detection.json`.

## YOLO training

For a local Roboflow-style YOLO dataset export:

```bash
python -m src.detection.train_yolo --data "path/to/data.yaml" --model yolov8n.pt --epochs 100 --imgsz 640 --project data/output/yolo_train --name letters_exp1
```

Replace dataset path and experiment name for your dataset.
