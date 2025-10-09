# ocr_recognition.py
import easyocr
import cv2
import numpy as np

def recognize_character(reader, segment_image, char_position):
    """
    Reconoce un carácter a partir de una imagen segmentada (100x50).

    Args:
        segment_image: Imagen en escala de grises o BGR de tamaño 100x50.
        char_position: Posición del carácter en la matrícula (0-6).

    Returns:
        Tupla: (carácter reconocido, confianza)
    """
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


def recognize_with_ocr_direct(plate_roi: np.ndarray, reader) -> tuple:
    """
    Reconoce la matrícula completa usando EasyOCR sin segmentación previa.

    Args:
        plate_roi: Región de interés de la matrícula
        reader: Lector EasyOCR ya inicializado

    Returns:
        (texto_matricula, confianza)
    """
    try:
        # Convertir a escala de grises si es necesario
        if len(plate_roi.shape) == 3:
            plate_gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
        else:
            plate_gray = plate_roi

        # Aplicar OCR directamente
        results = reader.readtext(plate_gray, detail=1)

        if not results:
            return "", 0.0

        # Obtener el texto con mayor confianza
        best_result = max(results, key=lambda x: x[2])
        text = best_result[1].replace(" ", "").upper()
        confidence = float(best_result[2])

        return text, confidence

    except Exception as e:
        print(f"Error en OCR directo: {str(e)}")
        return "", 0.0