# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
import cv2
import numpy as np
from pathlib import Path
from binary_image import binarise

def segment_license_plate(image, bbox, size, num_segments=7):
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
    x1, y1 = int(bbox[0]), int(bbox[1])
    x2, y2 = int(bbox[2]), int(bbox[3])

    # Recortar la región de la matrícula
    plate_roi = image[y1:y2, x1:x2]

    # Binarizar la región de la matrícula
    binary_plate = binarise(plate_roi)

    # Encontrar componentes conectados
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_plate, connectivity=8
    )

    # Filtrar componentes por área (eliminar ruido)
    # min_area = 50  # Área mínima para considerar un carácter
    # min_area = (binary_plate.shape[0] * binary_plate.shape[1]) // 100
    max_area = (binary_plate.shape[0] * binary_plate.shape[1]) // 5  # Área máxima

    valid_components = []
    for i in range(1, num_labels):  # Saltar el fondo (etiqueta 0)
        area = stats[i, cv2.CC_STAT_AREA]
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT:cv2.CC_STAT_TOP + 3]
        ratio = h / w
        extent = area / float(w * h)
        if 1.5 < ratio < 6 and area < max_area and (0.15 < extent < 0.75):
            valid_components.append({
                'label': i,
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'centroid': centroids[i],
                'ratio': ratio
            })
            # print(f"Componente {i}: Área={area}, Ratio={ratio:.2f}")

    # Escoger las 7 mayores areas
    if len(valid_components) > 7:
        valid_components.sort(key=lambda comp: comp["area"], reverse=True)
        valid_components = valid_components[:7]

    # Ordenar componentes por posición horizontal (de izquierda a derecha)
    valid_components.sort(key=lambda comp: comp['x'])

    # Extraer segmentos y estandarizar tamaño a 22x36
    segments = []
    segment_coords = []

    for comp in valid_components:
        x, y, w, h = comp['x'], comp['y'], comp['w'], comp['h']

        # Extraer el segmento del carácter
        char_segment = binary_plate[y:y + h, x:x + w]

        # Estandarizar tamaño a 22x36 (ancho x alto)
        standardized_segment = cv2.resize(char_segment, size)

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
    x1, y1 = int(bbox[0]), int(bbox[1])
    x2, y2 = int(bbox[2]), int(bbox[3])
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
    Crea una imagen que muestra todos los segmentos estandarizados (100x50).
    """
    if not segments:
        return np.zeros((50, 700), dtype=np.uint8)

    # Los segmentos ya están estandarizados a 100x50
    # Añadir espacio entre segmentos para mejor visualización
    segment_spacing = 10
    total_width = len(segments) * 100 + (len(segments) - 1) * segment_spacing

    # Crear imagen de visualización
    display_image = np.zeros((50, total_width), dtype=np.uint8)

    current_x = 0
    for i, segment in enumerate(segments):
        # Redimensionar segmento a 100x50 si es necesario
        if segment.shape != (50, 100):
            segment_resized = cv2.resize(segment, (100, 50))
        else:
            segment_resized = segment

        # Colocar segmento en la imagen de visualización
        display_image[:, current_x:current_x + 100] = segment_resized
        current_x += 100 + segment_spacing

        # Añadir línea separadora (excepto después del último)
        if i < len(segments) - 1:
            separator_x = current_x - segment_spacing // 2
            cv2.line(display_image, (separator_x, 0), (separator_x, 49), (128, 128, 128), 1)

    return display_image

def process_license_plate_segmentation(image_path, bbox):
    """
    Procesa una imagen y las coordenadas de su matrícula para segmentarla.
    """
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
        cv2.namedWindow(f'Caracteres (100x50)', cv2.WINDOW_NORMAL)
        cv2.imshow(f'Caracteres (100x50)', segments_display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
