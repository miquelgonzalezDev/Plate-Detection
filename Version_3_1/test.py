
import warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
import joblib
from platefinder import find_plate
from segmentation import *
from OCR.easyocr import recognize_character
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def test_preocr():
    fotos_dir = PROJECT_ROOT / "fotos2"
    output_dir = PROJECT_ROOT / "Version_3_1" / "prueba_preocr7_fotos2"
    malas = output_dir / "malas"
    buenas = output_dir / "buenas"
    weights = str(PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt")
    yolo_model = YOLO(weights)

    output_dir.mkdir(exist_ok=True, parents=True)
    malas.mkdir(exist_ok=True, parents=True)
    buenas.mkdir(exist_ok=True, parents=True)

    image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

    for image_path in fotos_dir.iterdir():
        if image_path.suffix.lower() not in image_extensions:
            continue  # saltar si no es imagen

        image = cv2.imread(str(image_path))

        bbox, confianza = find_plate(image_path, yolo_model)
        
        segments, binary_plate, segment_coords = segment_license_plate(image, bbox, (100, 50))
        
        # Visualización principal
        result_image = visualize_segmentation(image, bbox, segments, binary_plate, segment_coords)

        # Crear vista de segmentos
        segments_display = create_segments_display(segments) if segments else np.zeros((50, 700), dtype=np.uint8)

        # Convertir las imágenes a color si están en escala de grises
        def to_color(img):
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img

        binary_plate_color = to_color(binary_plate)
        segments_display_color = to_color(segments_display)
        result_image_color = to_color(result_image)

        # Redimensionar todas las imágenes a un mismo ancho (p. ej. 600 px)
        target_width = 600
        def resize_to_width(img, target_width):
            h, w = img.shape[:2]
            new_h = int(h * target_width / w)
            return cv2.resize(img, (target_width, new_h))

        result_resized = resize_to_width(result_image_color, target_width)
        binary_resized = resize_to_width(binary_plate_color, target_width)
        segments_resized = resize_to_width(segments_display_color, target_width)

        # Concatenar las tres imágenes en vertical
        combined_vertical = cv2.vconcat([result_resized, binary_resized, segments_resized])

        if len(segments) == 7:
            output_path = buenas / f"resultado_{image_path.stem}.jpg"
        else:
            output_path = malas / f"resultado_{image_path.stem}.jpg"
        cv2.imwrite(str(output_path), combined_vertical)

import pandas as pd
from pathlib import Path

def create_df():
    # === RUTAS ===
    imagenes_dir = PROJECT_ROOT / "Version_3_1" / "prueba_preocr3" / "buenas"
    csv_original = PROJECT_ROOT / "dataset" / "license_plate_truth.csv"
    csv_salida = PROJECT_ROOT / "Version_3_1" / "datos_filtrados.csv"

    # === 1. Cargar CSV original ===
    df = pd.read_csv(csv_original)

    # Suponemos que el CSV tiene una columna llamada "nombre" (ajusta según tu caso)
    columna_nombres = "photo_id"

    # === 2. Obtener nombres de imágenes de la carpeta ===
    image_paths = list(imagenes_dir.glob("resultado_*.*"))
    image_names = [p.name.replace("resultado_", "") for p in image_paths]
    print(image_paths)

    # === 3. Filtrar las filas del CSV original cuyos nombres estén en la lista ===
    df_filtrado = df[df[columna_nombres].isin(image_names)]

    # === 4. Guardar el nuevo CSV ===
    df_filtrado.to_csv(csv_salida, index=False)

    print(f"✅ CSV filtrado guardado en: {csv_salida}")
    print(f"Filas originales: {len(df)}, Filas filtradas: {len(df_filtrado)}")

test_preocr()
# create_df()