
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
import pandas as pd
from pathlib import Path
from main import main, load_sklearn_models
import easyocr
from ultralytics import YOLO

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

def test_model(model, type, truth, fotos, YOLO):
    m_buenas = 0
    m_malas = 0
    s_buenos = 0
    s_malos = 0
    for row in truth.itertuples(index=False):
        image_path = fotos / row[0]
        plate_text, confidence = main(image_path, YOLO, type, model, verbose=False, saving=False)
        if plate_text == str(row[1]):
            m_buenas += 1
        else:
            m_malas += 1
        for pos, simbol in enumerate(str(row[1])):
            try:
                if simbol == plate_text[pos]:
                    s_buenos += 1
                else:
                    s_malos += 1
            except:
                s_malos += 1
    m_total = m_buenas + m_malas
    s_total = s_buenos + s_malos
    return round(m_buenas/m_total, 2), round(s_buenos/s_total, 2)

def test_models(truth, fotos, YOLO):
    """
    Evalúa distintos modelos (OCR y sklearn) comparando sus predicciones
    con las matrículas reales del DataFrame 'truth'.
    """
    print("🧠 Iniciando evaluación de modelos...\n")

    # === Cargar modelos ===
    reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)
    SVM = load_sklearn_models('svm')
    KNN = load_sklearn_models('knn')
    RF  = load_sklearn_models('rf')

    # === Evaluar modelos ===
    resultados = []

    # OCR (EasyOCR)
    print("➡️ Probando modelo OCR...")
    m_acc, s_acc = test_model(reader, "ocr", truth, fotos, YOLO)
    resultados.append(("EasyOCR", "ocr", m_acc, s_acc))

    # SVM
    print("➡️ Probando modelo SVM...")
    m_acc, s_acc = test_model(SVM, "sklearn", truth, fotos, YOLO)
    resultados.append(("SVM", "sklearn", m_acc, s_acc))

    # KNN
    print("➡️ Probando modelo KNN...")
    m_acc, s_acc = test_model(KNN, "sklearn", truth, fotos, YOLO)
    resultados.append(("KNN", "sklearn", m_acc, s_acc))

    # Random Forest
    print("➡️ Probando modelo Random Forest...")
    m_acc, s_acc = test_model(RF, "sklearn", truth, fotos, YOLO)
    resultados.append(("Random Forest", "sklearn", m_acc, s_acc))

    # === Mostrar resultados ===
    print("\n📊 RESULTADOS FINALES 📊")
    print("=" * 60)
    print(f"{'Modelo':<15} {'Tipo':<10} {'Matrículas OK':>15} {'Símbolos OK':>15}")
    print("-" * 60)

    for modelo, tipo, m_acc, s_acc in resultados:
        print(f"{modelo:<15} {tipo:<10} {m_acc:>15.2f} {s_acc:>15.2f}")

    print("=" * 60)

    # Retornar resultados si se quieren usar después
    return resultados

if __name__ == '__main__':
    # test_preocr()
    create_df()
    # fotos = PROJECT_ROOT / "fotos"
    # df = pd.read_csv(PROJECT_ROOT / "Version_3_1" / "license_plate_truth.csv")
    # weights = PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt"
    # yolo_model = YOLO(weights)

    # test_models(df, fotos, yolo_model)
