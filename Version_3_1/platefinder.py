from pathlib import Path
from ultralytics import YOLO
import cv2
import sys
import numpy as np
import json

def find_plate(image, model):
    results = model.predict(source= image, imgsz=640, conf=0.05, iou=0.5, device="cpu", save=False, verbose=False)
    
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
            