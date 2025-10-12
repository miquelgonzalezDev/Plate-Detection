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
import random

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def save_image(image_path, segments, plate_text):
    output_dir = PROJECT_ROOT / "Version_3_1" / "results"
    base_name = Path(image_path).stem
    segments_display = create_segments_display(segments)

    # Añadir caracteres reconocidos sobre cada segmento
    segments_annotated = segments_display.copy()
    if len(segments_annotated.shape) == 2:
        segments_annotated = cv2.cvtColor(segments_annotated, cv2.COLOR_GRAY2BGR)

    current_x = 0
    segment_spacing = 10
    for i, char in enumerate(plate_text):
        # Posición del texto sobre cada segmento
        text_x = current_x + 30
        text_y = 40
        cv2.putText(segments_annotated, char, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)
        current_x += 100 + segment_spacing

    segments_output = output_dir / f"{base_name}_caracteres.jpg"
    cv2.imwrite(str(segments_output), segments_annotated)

def load_sklearn_models(model):
    """Carga los modelos de sklearn entrenados."""
    models_dir = PROJECT_ROOT / "Version_3_1" / "models" / "modelos_good"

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
            # Para modelos con probabilidades (RF, KNN con weights)
            probabilities = model.predict_proba([segment_normalized])[0]
            confidence = float(np.max(probabilities))
        elif hasattr(model, 'decision_function'):
            # Para SVM: normalizar la función de decisión
            decision = model.decision_function([segment_normalized])[0]

            # Si es multiclase, tomar el máximo
            if isinstance(decision, np.ndarray):
                max_decision = float(np.max(decision))
            else:
                max_decision = float(decision)

            # Normalizar usando sigmoid para convertir a rango [0, 1]
            # La función sigmoid: 1 / (1 + e^(-x))
            confidence = 1.0 / (1.0 + np.exp(-max_decision / 1000))  # Escalar para estabilidad
        else:
            # Para KNN básico sin probabilidades
            confidence = 1.0

        return str(prediction), confidence

    except Exception as e:
        print(f"Error en reconocimiento sklearn: {str(e)}")
        return None, 0.0


def main(image_path, yolo_model, recognition_mode='ocr', model=None, verbose=True, saving=False):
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

    image = cv2.imread(str(image_path))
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

    if verbose or saving:
        # Visualización principal
        result_image = visualize_segmentation(image, bbox, segments, binary_plate, segment_coords)

        # Crear vista de segmentos
        segments_display = create_segments_display(segments) if segments else np.zeros((50, 700), dtype=np.uint8)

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

        # Convertir las imágenes a color si están en escala de grises
        def to_color(img):
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img

        binary_plate_color = to_color(binary_plate)
        segments_display_color = to_color(segments_annotated)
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
        
        if saving: 
            output_dir = PROJECT_ROOT / "Version_3_1" / "results_ocr" 
            output_dir.mkdir(exist_ok=True, parents=True) 
            output_path = output_dir / f"{image_path.stem}_caracteres.jpg" 
            cv2.imwrite(str(output_path), combined_vertical)

        if verbose:
            cv2.namedWindow('Resultado completo', cv2.WINDOW_NORMAL)
            cv2.imshow('Resultado completo', combined_vertical)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    return plate_text, avg_confidence


if __name__ == '__main__':
    # Cargar modelo YOLO
    weights = PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt"
    yolo_model = YOLO(weights)

    # ELEGIR MODO DE FUNCIONAMIENTO
    print("\n" + "=" * 70)
    print("SELECCIONAR MODO DE FUNCIONAMENTO")
    print("=" * 70)
    print("1. Leer una imagen")
    print("2. Leer imagen aleatoria")
    print("3. Leer todas las imagenes")
    print("=" * 70)

    mode = input("Seleccione una opción (1-3): ").strip()
    if not Path(weights).exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    imagenes = None

    if mode == "1":
        iters = 1

        # Configuración
        verbose = True
        saving = False
        image_path = PROJECT_ROOT / "fotos" / "PRUEBA.jpg"

        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
    
    elif mode == '2':
        iters = 1

        # Configuración
        verbose = True
        saving = False
        fotos_dir = PROJECT_ROOT / "fotos"
        image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

        # Listar todas las imágenes válidas
        imagenes = [p for p in fotos_dir.iterdir() if p.suffix.lower() in image_extensions]

        # Elegir una aleatoria
        if imagenes:
            image_path = random.choice(imagenes)
    
    elif mode == '3':
        # Configuración
        verbose = False
        saving = True
        results = []
        fotos_dir = PROJECT_ROOT / "fotos"
        image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

        # Listar todas las imágenes válidas
        imagenes = [p for p in fotos_dir.iterdir() if p.suffix.lower() in image_extensions]

        iters = len(imagenes)
    
    else:
        print("✗ Opción no válida")
        exit(1)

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

    if choice == '1':
        model_key = 'ocr'
        # Usar OCR
        # Inicializar el lector OCR para español (y opcionalmente inglés, común en matrículas)
        reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)  # Cambiar a gpu=True si tienes CUDA

        inicio = time.perf_counter()

        for i in range(iters):
            if saving:
                image_path = imagenes[i]
            plate_text, confidence = main(image_path, yolo_model, recognition_mode='ocr', model=reader, verbose=verbose, saving=saving)
            if saving:
                results.append({
                    'imagen': image_path.name,
                    'matricula': plate_text,
                    'confianza': confidence
                })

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

        inicio = time.perf_counter()

        for i in range(iters):
            if saving:
                image_path = imagenes[i]
            plate_text, confidence = main(image_path, yolo_model,
                recognition_mode='sklearn',
                model=sklearn_model, 
                verbose=verbose, 
                saving=saving)
            if saving:
                results.append({
                    'imagen': image_path.name,
                    'matricula': plate_text,
                    'confianza': confidence
                })

    else:
        print("✗ Opción no válida")
        exit(1)
    
    if saving:
        # Guardar resumen en archivo de texto
        summary_file = PROJECT_ROOT / "Version_3_1" / f"results_{model_key}"  / "resumen_resultados.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("RESUMEN DE RECONOCIMIENTO DE MATRÍCULAS\n")
            f.write("=" * 70 + "\n\n")

            for result in results:
                f.write(f"Imagen: {result['imagen']}\n")
                f.write(f"Matrícula: {result['matricula']}\n")
                f.write(f"Confianza: {result['confianza']:.2%}\n")
                f.write("-" * 70 + "\n")

            # Estadísticas
            successful = [r for r in results if r['matricula'] != 'ERROR']
            avg_conf = np.mean([r['confianza'] for r in successful]) if successful else 0.0

            f.write(f"\nESTADÍSTICAS:\n")
            f.write(f"Total procesadas: {len(results)}\n")
            f.write(f"Exitosas: {len(successful)}\n")
            f.write(f"Errores: {len(results) - len(successful)}\n")
            f.write(f"Confianza promedio: {avg_conf:.2%}\n")

        print(f"\n{'=' * 60}")
        print(f"✓ PROCESO COMPLETADO")
        print(f"✓ Resumen guardado en: {summary_file}")
        print(f"{'=' * 60}")

    fin = time.perf_counter()
    print(f"⏱️ Tiempo total: {fin - inicio:.2f} segundos")