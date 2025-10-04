from pathlib import Path
from ultralytics import YOLO
import cv2
import sys
import numpy as np
import json

# compute project root so all paths are relative and portable
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# relative (project-root) paths
weights = str(PROJECT_ROOT / "Version_2.0" / "YOLO" / "best.pt")
img_path = str(PROJECT_ROOT / "fotos" / "PRUEBA.jpg")
out_dir = PROJECT_ROOT / "runs" / "detect" / "from_use"

# checks
if not Path(weights).exists():
    raise FileNotFoundError(f"Weights not found: {weights}")
if not Path(img_path).exists():
    raise FileNotFoundError(f"Image not found: {img_path}")

model = YOLO(weights)
print("Model class names:", model.names)

def find_plate(image, model):
    results = model.predict(source= image, imgsz=640, conf=0.05, iou=0.5, device="cpu", save=False)
    
    r = results[0]
    boxes = getattr(r, "boxes", None)

    if boxes is None or len(boxes) == 0:
        print("No plate detected.")
        return None
    else:
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        obj = max(conf)
        for i, confi in enumerate(conf):
            if confi == obj:
                return xyxy[i], obj
            