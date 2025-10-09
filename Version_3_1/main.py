"""
Created by: Miquel Gonzalez
Created on: 07/10/2025
"""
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
import easyocr

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_sklearn_models(model):
    """Carga los modelos de sklearn entrenados."""
    models_dir = PROJECT_ROOT / "Version_3_1" / "models" / "modelos_entrenados"

    path = models_dir / f"{model}_model.pkl"

    if path.exists():
        ret = joblib.load(path)
        print(f"✓ Modelo {model.upper()} cargado")
        return ret
    print(f"⚠ Modelo {model.upper()} no encontrado en {path}")
    return None

def recognize_with_sklearn(segment: np.ndarray, model, char_position: int = -1) -> tuple:
    """
    Reconoce un carácter usando modelos sklearn.

    Args:
        segment: Imagen del carácter (ya binarizada y estandarizada)
        model: Modelo sklearn cargado
        char_position: Posición del carácter en la matrícula (0-6)

    Returns:
        (carácter, confianza)
    """
    try:
        # Asegurar que la imagen está en escala de grises
        if len(segment.shape) == 3:
            segment = cv2.cvtColor(segment, cv2.COLOR_BGR2GRAY)

        # Normalizar y aplanar
        segment_normalized = segment.flatten() / 255.0

        # Predecir
        prediction = model.predict([segment_normalized])[0]

        # Obtener confianza (si el modelo lo soporta)
        confidence = 0.0
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba([segment_normalized])[0]
            confidence = float(np.max(probabilities))
        elif hasattr(model, 'decision_function'):
            # Para SVM
            decision = model.decision_function([segment_normalized])[0]
            if isinstance(decision, np.ndarray):
                confidence = float(np.max(decision))
            else:
                confidence = abs(float(decision))
        else:
            confidence = 1.0  # KNN sin probabilidades

        return str(prediction), confidence

    except Exception as e:
        print(f"Error en reconocimiento sklearn: {str(e)}")
        return None, 0.0


def main(image_path, yolo_model, recognition_mode='ocr', model=None, verbose=True):
    """
    Procesa una imagen de matrícula.

    Args:
        image_path: Ruta a la imagen
        yolo_model: Modelo YOLO para detección
        recognition_mode: 'ocr' o 'sklearn'
        sklearn_model: Modelo sklearn a usar (si mode='sklearn')
    """
    if verbose:
        print("=" * 70)
        print(f"Procesando imagen: {Path(image_path).name}")
        print(f"Modo de reconocimiento: {recognition_mode.upper()}")
        print("=" * 70)

    # Cargar imagen
        print("\nCargando imagen:")
        print("-" * 70)

    image = cv2.imread(image_path)
    if image is None:
        print(f"✗ Error: No se pudo cargar la imagen {image_path}")
        return
    else:
        if verbose:
            print(f"✓ Imagen cargada correctamente")

    # Detectar matrícula
    if verbose:
        print("\nEncontrando matrícula:")
        print("-" * 70)

    bbox, confianza = find_plate(image_path, yolo_model)
    if verbose:
        print(f"✓ Matrícula encontrada (confianza: {confianza:.2%})")

    # Segmentar caracteres
        print("\nSegmentando matrícula:")
        print("-" * 70)

    if recognition_mode == 'ocr':
        size = (50, 100)
    else:
        size = (22, 36)
    segments, binary_plate, segment_coords = segment_license_plate(image, bbox, size)
    if verbose:
        print(f"✓ Caracteres detectados: {len(segments)}")

    # Reconocer cada carácter
        print("\nReconociendo caracteres:")
        print("-" * 70)

    plate_text = ""
    char_confidences = []

    for i, segment in enumerate(segments):
        if recognition_mode == 'ocr':
            char, conf = recognize_character(model, segment, char_position=i)
        elif recognition_mode == 'sklearn':
            if model is None:
                print("✗ Error: No se proporcionó modelo sklearn")
                return
            char, conf = recognize_with_sklearn(segment, model, char_position=i)
        else:
            print(f"✗ Modo de reconocimiento no válido: {recognition_mode}")
            return

        if char:
            plate_text += char
            char_confidences.append(conf)
            if verbose:
                print(f"  Carácter {i+1}: '{char}' (confianza: {conf:.2%})")
        else:
            plate_text += "?"
            char_confidences.append(0.0)
            if verbose:
                print(f"  Carácter {i+1}: NO RECONOCIDO")

    # Calcular confianza promedio
    avg_confidence = np.mean(char_confidences) if char_confidences else 0.0

    if verbose:
        print("-" * 70)
        print(f"✓ Texto final: {plate_text}")
        print(f"✓ Confianza media: {avg_confidence:.2%}")
        print("=" * 70)

        # Visualizar resultado
        result_image = visualize_segmentation(
            image, bbox, segments, binary_plate, segment_coords
        )

        # Añadir texto reconocido a la imagen
        result_with_text = result_image.copy()
        text_y = result_with_text.shape[0] - 20
        cv2.putText(result_with_text, f"Matricula: {plate_text}",
                    (10, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(result_with_text, f"Modo: {recognition_mode.upper()} | Conf: {avg_confidence:.1%}",
                    (10, text_y + 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2, cv2.LINE_AA)

        # Mostrar imagen principal con segmentación
        cv2.imshow(f'Segmentacion de {Path(image_path).name}', result_with_text)

        # Mostrar placa binarizada
        cv2.namedWindow('Placa Binarizada', cv2.WINDOW_NORMAL)
        cv2.imshow('Placa Binarizada', binary_plate)

        # Mostrar segmentos individuales
        if segments:
            segments_display = create_segments_display(segments)

            # Añadir caracteres reconocidos sobre cada segmento
            segments_annotated = segments_display.copy()
            if len(segments_annotated.shape) == 2:
                segments_annotated = cv2.cvtColor(segments_annotated, cv2.COLOR_GRAY2BGR)

            current_x = 0
            segment_spacing = 10
            for i, char in enumerate(plate_text):
                text_x = current_x + 30
                text_y = 40
                cv2.putText(segments_annotated, char, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)
                current_x += 100 + segment_spacing

            cv2.namedWindow('Caracteres Reconocidos', cv2.WINDOW_NORMAL)
            cv2.imshow('Caracteres Reconocidos', segments_annotated)

        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    return plate_text


if __name__ == '__main__':
    # Configuración
    image_path = str(PROJECT_ROOT / "fotos" / "IMG-20250912-WA0016.jpg")
    weights = str(PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt")

    # Validar rutas
    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Cargar modelo YOLO
    yolo_model = YOLO(weights)

    # ELEGIR MODO DE RECONOCIMIENTO
    print("\n" + "=" * 70)
    print("SELECCIONAR MODO DE RECONOCIMIENTO")
    print("=" * 70)
    print("1. OCR (EasyOCR)")
    print("2. SVM (Support Vector Machine)")
    print("3. KNN (K-Nearest Neighbors)")
    print("4. Random Forest")
    print("=" * 70)

    choice = input("Seleccione una opción (1-4): ").strip()

    inicio = time.perf_counter()

    if choice == '1':
        # Usar OCR
        # Inicializar el lector OCR para español (y opcionalmente inglés, común en matrículas)
        reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)  # Cambiar a gpu=True si tienes CUDA
        main(image_path, yolo_model, recognition_mode='ocr', model=reader)

    elif choice in ['2', '3', '4']:
        # Seleccionar modelo
        model_map = {
            '2': ('svm', 'SVM'),
            '3': ('knn', 'KNN'),
            '4': ('rf', 'Random Forest')
        }

        model_key, model_name = model_map[choice]

        # Cargar modelos sklearn
        sklearn_model = load_sklearn_models(model_key)

        if not sklearn_model:
            print(f"✗ Modelo {model_name} no disponible")
            print("Ejecute primero: python Version_3_1/models/create_models.py")
            exit(1)

        print(f"\n✓ Usando modelo: {model_name}\n")
        main(image_path, yolo_model,
             recognition_mode='sklearn',
             model=sklearn_model)

    else:
        print("✗ Opción no válida")
        exit(1)
    
    fin = time.perf_counter()
    print(f"⏱️ Tiempo total: {fin - inicio:.2f} segundos")