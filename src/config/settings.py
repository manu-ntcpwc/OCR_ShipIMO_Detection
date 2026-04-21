import os
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT / ".env")

# OCR
EASYOCR_LANG_LIST = os.getenv("EASYOCR_LANG_LIST", "en").split(",")
ALLOWLIST = os.getenv("OCR_ALLOWLIST", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz")
MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "0.25"))
GPU_ENABLED = os.getenv("OCR_GPU_ENABLED", "false").lower() == "true"

#Path
BASE_DIR = Path(os.getenv("OCR_BASE_DIR", Path.cwd()))
INPUT_DIR = Path(os.getenv("OCR_INPUT_DIR", BASE_DIR / "data" / "input"))
OUTPUT_DIR = Path(os.getenv("OCR_OUTPUT_DIR", BASE_DIR / "data" / "output"))

#Vide source
VIDEO_SOURCE = os.getenv("OCR_VIDEO_SOURCE", "0")
FRAME_SAMPLING_RATE = int(os.getenv("OCR_FRAME_SAMPLING_RATE", "1"))

#YOLO detection
YOLO_WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", BASE_DIR / "models" / "yolo" / "best.pt"))
YOLO_DEVICE = os.getenv("YOLO_DEVICE", None)
YOLO_CONF_THRES = float(os.getenv("YOLO_CONF_THRES", "0.25"))
YOLO_IOU_THRES = float(os.getenv("YOLO_IOU_THRES", "0.45"))
YOLO_MAX_DET = int(os.getenv("YOLO_MAX_DET", "100"))

#Pipelilne output
PIPELINE_OUTPUT_SUBDIR = os.getenv("PIPELINE_OUTPUT_SUBDIR", "predictions")
VIDEO_PIPELINE_OUTPUT_SUBDIR = os.getenv("VIDEO_PIPELINE_OUTPUT_SUBDIR", "video")