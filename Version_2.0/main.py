# -*- coding: utf-8 -*-
"""
Created on 04/10/2025
By: Cristian Rey
"""

from pathlib import Path
from ultralytics import YOLO
import cv2
import sys
import numpy as np
from platefinder import find_plate
from segmentation import process_license_plate_segmentation

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def main(image_path, model):
    print("Se va a procesar la imagen:", Path(image_path).name)

    bbox, confianza = find_plate(image_path, model)

    print("Se ha encontrado la matrícula con una confianza de", confianza)

    process_license_plate_segmentation(image_path, bbox)

if __name__=='__main__':
    image_path = str(PROJECT_ROOT / "fotos" / "PRUEBA.jpg")
    weights = str(PROJECT_ROOT / "Version_2.0" / "YOLO" / "best.pt")

    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    model = YOLO(weights)
    main(image_path, model)