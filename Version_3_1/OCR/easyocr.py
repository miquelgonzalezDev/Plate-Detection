# ocr_recognition.py
import easyocr
import cv2
import numpy as np

def recognize_character(segment_image, char_position):
    """
    Reconoce un carácter a partir de una imagen segmentada (100x50).

    Args:
        segment_image: Imagen en escala de grises o BGR de tamaño 100x50.
        char_position: Posición del carácter en la matrícula (0-6).

    Returns:
        Tupla: (carácter reconocido, confianza)
    """
    # Inicializar el lector OCR para español (y opcionalmente inglés, común en matrículas)
    reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)  # Cambiar a gpu=True si tienes CUDA

    # Asegurarse de que la imagen está en formato BGR (OpenCV)
    if len(segment_image.shape) == 2:
        segment_image = cv2.cvtColor(segment_image, cv2.COLOR_GRAY2BGR)

    # Definir el allowlist según la posición
    if char_position < 4:  # Primeros 4 caracteres: dígitos
        allowlist = '0123456789'
    else:  # Últimos 3 caracteres: letras
        allowlist = 'BCDFGHJKLMNPRSTVWXYZ'

    # Realizar OCR en el segmento con allowlist
    results = reader.readtext(segment_image,
                              detail=1,
                              paragraph=False,
                              contrast_ths=0.1,
                              adjust_contrast=0.5,
                              text_threshold=0.5,
                              allowlist=allowlist)  # Restringir caracteres

    if results:
        _, text, confidence = results[0]
        return text.strip(), confidence
    else:
        return "", 0.0
