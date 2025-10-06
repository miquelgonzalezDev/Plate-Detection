"""
Created by: Miquel Gonzalez
Created on: 07/10/2025
"""
from pathlib import Path
from ultralytics import YOLO
import cv2
import sys
import numpy as np
from platefinder import find_plate
from segmentation import *
from OCR.easyocr import recognize_character  # Importar la función OCR

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main(image_path, model):
    print("Se va a procesar la imagen:", Path(image_path).name)

    bbox, confianza = find_plate(image_path, model)

    print("Se ha encontrado la matrícula con una confianza de", confianza)

    # Cargar imagen
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: No se pudo cargar la imagen {image_path}")
        return

    # Segmentar la matrícula usando componentes conectados
    segments, binary_plate, segment_coords = segment_license_plate(
        image, bbox
    )

    print(f"Caracteres detectados: {len(segments)}")

    # Reconocer cada carácter usando OCR
    plate_text = ""
    for i, segment in enumerate(segments):
        char, conf = recognize_character(segment, char_position=i)  # Pasar la posición
        if char:
            plate_text += char
            print(f"Carácter {i+1}: {char} (confianza: {conf:.2f})")
        else:
            plate_text += "?"
            print(f"Carácter {i+1}: no reconocido")


    print(f"Texto final de la matrícula: {plate_text}")

    # Visualizar resultado
    result_image = visualize_segmentation(
        image, bbox, segments, binary_plate, segment_coords
    )

    # Mostrar imagen principal con segmentación
    cv2.imshow(f'Segmentacion de {Path(image_path).name}', result_image)

    # Mostrar placa binarizada
    cv2.namedWindow(f'Placa Binarizada', cv2.WINDOW_NORMAL)
    cv2.imshow(f'Placa Binarizada', binary_plate)

    # Mostrar segmentos individuales estandarizados
    if segments:
        segments_display = create_segments_display(segments)
        cv2.namedWindow(f'Caracteres (50*100)', cv2.WINDOW_NORMAL)
        cv2.imshow(f'Caracteres (50*100)', segments_display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__=='__main__':
    image_path = str(PROJECT_ROOT / "fotos" / "PRUEBA.jpg")
    weights = str(PROJECT_ROOT / "Version_3.0" / "YOLO" / "best.pt")

    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = YOLO(weights)
    main(image_path, model)
