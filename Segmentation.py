# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
import cv2
import numpy as np
import json
from pathlib import Path
from binary_image import binarise


def load_detections_from_json(json_path):
    """Carga las detecciones desde un archivo JSON."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def segment_license_plate(image, bbox, num_segments=7):
    """
    Segmenta una matrícula en el número especificado de partes.

    Args:
        image: Imagen original
        bbox: Diccionario con coordenadas de la matrícula
        num_segments: Número de segmentos (por defecto 7 para matrícula española)

    Returns:
        Lista de segmentos recortados
    """
    # Extraer coordenadas
    x1, y1 = int(bbox['x1']), int(bbox['y1'])
    x2, y2 = int(bbox['x2']), int(bbox['y2'])

    # Recortar la región de la matrícula
    plate_roi = image[y1:y2, x1:x2]

    # Binarizar la región de la matrícula para mejor segmentación
    binary_plate = binarise(plate_roi)

    # Calcular el ancho de cada segmento
    plate_width = x2 - x1
    segment_width = plate_width // num_segments

    segments = []
    segment_coords = []

    for i in range(num_segments):
        # Calcular coordenadas del segmento
        seg_x1 = i * segment_width
        seg_x2 = (i + 1) * segment_width if i < num_segments - 1 else plate_width

        # Recortar segmento de la placa binarizada
        segment = binary_plate[:, seg_x1:seg_x2]
        segments.append(segment)

        # Guardar coordenadas relativas
        segment_coords.append((seg_x1, 0, seg_x2, binary_plate.shape[0]))

    return segments, binary_plate, segment_coords


def visualize_segmentation(original_image, bbox, segments, binary_plate, segment_coords):
    """
    Visualiza la imagen original con la matrícula detectada y sus segmentos.
    """
    # Crear copia de la imagen original
    result_image = original_image.copy()

    # Dibujar rectángulo de la matrícula detectada
    x1, y1 = int(bbox['x1']), int(bbox['y1'])
    x2, y2 = int(bbox['x2']), int(bbox['y2'])
    cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(result_image, 'MATRICULA', (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Dibujar líneas de segmentación
    for i, (seg_x1, seg_y1, seg_x2, seg_y2) in enumerate(segment_coords):
        if i > 0:  # No dibujar la primera línea (borde izquierdo)
            line_x = x1 + seg_x1
            cv2.line(result_image, (line_x, y1), (line_x, y2), (255, 0, 0), 1)

        # Numerar cada segmento
        center_x = x1 + (seg_x1 + seg_x2) // 2
        center_y = y1 + (y2 - y1) // 2
        cv2.putText(result_image, str(i + 1), (center_x - 5, center_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

    return result_image


def process_license_plate_segmentation(image_path, json_path):
    """
    Procesa una imagen y su archivo JSON de detecciones para segmentar matrículas.
    """
    # Cargar imagen
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: No se pudo cargar la imagen {image_path}")
        return

    # Cargar detecciones
    try:
        detections_data = load_detections_from_json(json_path)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo JSON {json_path}")
        return

    if not detections_data['detections']:
        print("No se encontraron detecciones en el archivo JSON")
        return

    print(f"Procesando imagen: {detections_data['image_name']}")
    print(f"Detecciones encontradas: {len(detections_data['detections'])}")

    for i, detection in enumerate(detections_data['detections']):
        print(f"\nProcesando detección {i + 1}:")
        print(f"Clase: {detection['class']}")
        print(f"Confianza: {detection['confidence']:.3f}")

        # Segmentar la matrícula
        segments, binary_plate, segment_coords = segment_license_plate(
            image, detection['bbox'], num_segments=7
        )

        # Visualizar resultado
        result_image = visualize_segmentation(
            image, detection['bbox'], segments, binary_plate, segment_coords
        )

        # Mostrar imagen principal con segmentación
        cv2.namedWindow(f'Segmentación - Detección {i + 1}', cv2.WINDOW_NORMAL)
        cv2.imshow(f'Segmentación - Detección {i + 1}', result_image)

        # Mostrar placa binarizada
        cv2.namedWindow(f'Placa Binarizada - Detección {i + 1}', cv2.WINDOW_NORMAL)
        cv2.imshow(f'Placa Binarizada - Detección {i + 1}', binary_plate)

        # Mostrar segmentos individuales
        segments_display = create_segments_display(segments)
        cv2.namedWindow(f'Segmentos - Detección {i + 1}', cv2.WINDOW_NORMAL)
        cv2.imshow(f'Segmentos - Detección {i + 1}', segments_display)

        print("Presiona cualquier tecla para continuar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def create_segments_display(segments):
    """
    Crea una imagen que muestra todos los segmentos juntos horizontalmente.
    """
    if not segments:
        return np.zeros((50, 200), dtype=np.uint8)

    # Encontrar la altura máxima
    max_height = max(seg.shape[0] for seg in segments)

    # Redimensionar todos los segmentos a la misma altura
    resized_segments = []
    for seg in segments:
        if seg.shape[0] != max_height:
            resized_seg = cv2.resize(seg, (seg.shape[1], max_height))
        else:
            resized_seg = seg
        resized_segments.append(resized_seg)

    # Concatenar horizontalmente
    segments_combined = np.hstack(resized_segments)

    # Añadir separadores entre segmentos
    result = segments_combined.copy()
    current_x = 0
    for i, seg in enumerate(resized_segments[:-1]):
        current_x += seg.shape[1]
        cv2.line(result, (current_x, 0), (current_x, max_height - 1), (128, 128, 128), 1)
        current_x += 1

    return result


def main():
    """Función principal para probar la segmentación."""
    # Rutas de ejemplo
    PROJECT_ROOT = Path(__file__).resolve().parent
    json_path = PROJECT_ROOT / "runs" / "detect" / "from_use" / "PRUEBA2_detections.json"
    image_path = PROJECT_ROOT / "fotos" / "PRUEBA2.jpg"

    # Verificar que los archivos existen
    if not json_path.exists():
        print(f"Error: No se encontró el archivo JSON {json_path}")
        return

    if not image_path.exists():
        print(f"Error: No se encontró la imagen {image_path}")
        return

    # Procesar segmentación
    process_license_plate_segmentation(str(image_path), str(json_path))


if __name__ == "__main__":
    main()