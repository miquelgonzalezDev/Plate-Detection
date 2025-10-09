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
    Segmenta una matrícula utilizando componentes conectados.

    Args:
        image: Imagen original
        bbox: Diccionario con coordenadas de la matrículad
        num_segments: Número esperado de segmentos

    Returns:
        Lista de segmentos recortados, imagen binarizada, coordenadas
    """
    # Extraer coordenadas
    x1, y1 = int(bbox['x1']), int(bbox['y1'])
    x2, y2 = int(bbox['x2']), int(bbox['y2'])

    # Recortar la región de la matrícula
    plate_roi = image[y1:y2, x1:x2]

    # Binarizar la región de la matrícula
    binary_plate = binarise(plate_roi)



    # Encontrar componentes conectados
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_plate, connectivity=8
    )

    # Filtrar componentes por área (eliminar ruido)
    min_area = 50  # Área mínima para considerar un carácter
    max_area = (binary_plate.shape[0] * binary_plate.shape[1]) // 5  # Área máxima

    valid_components = []
    for i in range(1, num_labels):  # Saltar el fondo (etiqueta 0)
        area = stats[i, cv2.CC_STAT_AREA]
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT:cv2.CC_STAT_TOP + 3]
        ratio = h / w
        if (min_area <= area <= max_area) and 1.5 < ratio < 3:
            valid_components.append({
                'label': i,
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'centroid': centroids[i]
            })

    # Ordenar componentes por posición horizontal (de izquierda a derecha)
    valid_components.sort(key=lambda comp: comp['x'])

    # Extraer segmentos y estandarizar tamaño a 40x20
    segments = []
    segment_coords = []

    for comp in valid_components:
        x, y, w, h = comp['x'], comp['y'], comp['w'], comp['h']

        # Extraer el segmento del carácter
        char_segment = binary_plate[y:y + h, x:x + w]

        # Estandarizar tamaño a 40x20
        standardized_segment = cv2.resize(char_segment, (20, 40))

        segments.append(standardized_segment)
        segment_coords.append((x, y, x + w, y + h))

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
    cv2.putText(result_image, f'MATRICULA ({len(segments)} chars)', (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Dibujar rectángulos para cada carácter detectado
    for i, (seg_x1, seg_y1, seg_x2, seg_y2) in enumerate(segment_coords):
        # Convertir coordenadas relativas a absolutas
        abs_x1 = x1 + seg_x1
        abs_y1 = y1 + seg_y1
        abs_x2 = x1 + seg_x2
        abs_y2 = y1 + seg_y2

        # Dibujar rectángulo del carácter
        cv2.rectangle(result_image, (abs_x1, abs_y1), (abs_x2, abs_y2), (255, 0, 0), 1)

        # Numerar cada carácter
        center_x = abs_x1 + (abs_x2 - abs_x1) // 2
        center_y = abs_y1 + (abs_y2 - abs_y1) // 2
        cv2.putText(result_image, str(i + 1), (center_x - 5, center_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    return result_image


def create_segments_display(segments):
    """
    Crea una imagen que muestra todos los segmentos estandarizados (40x20).
    """
    if not segments:
        return np.zeros((40, 140), dtype=np.uint8)

    # Los segmentos ya están estandarizados a 40x20
    # Añadir espacio entre segmentos para mejor visualización
    segment_spacing = 5
    total_width = len(segments) * 20 + (len(segments) - 1) * segment_spacing

    # Crear imagen de visualización
    display_image = np.zeros((40, total_width), dtype=np.uint8)

    current_x = 0
    for i, segment in enumerate(segments):
        # Colocar segmento en la imagen de visualización
        display_image[:, current_x:current_x + 20] = segment
        current_x += 20 + segment_spacing

        # Añadir línea separadora (excepto después del último)
        if i < len(segments) - 1:
            separator_x = current_x - segment_spacing // 2
            cv2.line(display_image, (separator_x, 0), (separator_x, 39), (128, 128, 128), 1)

    return display_image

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

        # Segmentar la matrícula usando componentes conectados
        segments, binary_plate, segment_coords = segment_license_plate(
            image, detection['bbox']
        )

        print(f"Caracteres detectados: {len(segments)}")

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

        # Mostrar segmentos individuales estandarizados
        if segments:
            segments_display = create_segments_display(segments)
            cv2.namedWindow(f'Caracteres (40x20) - Detección {i + 1}', cv2.WINDOW_NORMAL)
            cv2.imshow(f'Caracteres (40x20) - Detección {i + 1}', segments_display)

        print("Presiona cualquier tecla para continuar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main():
    """Función principal para probar la segmentación."""
    # Rutas de ejemplo
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    json_path = PROJECT_ROOT / "Version_1.0" / "runs" / "detect" / "from_use" / "PRUEBA_detections.json"
    image_path = PROJECT_ROOT / "fotos" / "PRUEBA.jpg"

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