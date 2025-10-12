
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
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import shutil
import Levenshtein

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def test_preocr():
    fotos_dir = PROJECT_ROOT / "mat_españolas"
    output_dir = PROJECT_ROOT / "Version_3_1" / "prueba_fotos_fuera"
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
        try:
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
        except:
            pass

def create_df():
    # === RUTAS ===
    imagenes_dir = PROJECT_ROOT / "Version_3_1" / "prueba_fotos_fuera" / "buenas"
    csv_original = PROJECT_ROOT / "matriculas.csv"
    csv_salida = PROJECT_ROOT / "matriculas filtradas.csv"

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

def test_model(model, type, truth, fotos, YOLO, return_preds=False):
    m_buenas = 0
    m_malas = 0
    s_buenos = 0
    s_malos = 0
    y_true_char = []
    y_pred_char = []
    similarities = []

    for _, row in truth.iterrows():
        image_path = fotos / row['photo_id']
        plate_text, confidence = main(image_path, YOLO, type, model, verbose=False, saving=False)

        real_plate = str(row['license_plate']).strip()
        pred_plate = str(plate_text).strip()

        dist = Levenshtein.distance(real_plate, pred_plate)
        similarity = 1 - dist / max(len(real_plate), len(pred_plate))
        similarities.append(similarity)

        # Comparar matrícula completa
        if pred_plate == real_plate:
            m_buenas += 1
        else:
            m_malas += 1

        # Comparar carácter a carácter
        for pos, simbol in enumerate(real_plate):
            if pos < len(pred_plate):
                y_true_char.append(simbol)
                y_pred_char.append(pred_plate[pos])
                if simbol == pred_plate[pos]:
                    s_buenos += 1
                else:
                    s_malos += 1
            else:
                # si la predicción se quedó corta, marcamos como error
                y_true_char.append(simbol)
                y_pred_char.append("_")  # marcador de falta
                s_malos += 1

    m_total = m_buenas + m_malas
    s_total = s_buenos + s_malos
    acc_m = round(m_buenas / m_total, 2)
    acc_s = round(s_buenos / s_total, 2)

    if return_preds:
        return acc_m, acc_s, y_true_char, y_pred_char, np.mean(similarities)
    return acc_m, acc_s

def test_models(truth, fotos, YOLO):
    print("🧠 Iniciando evaluación de modelos...\n")

    reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)
    SVM = load_sklearn_models('svm')
    KNN = load_sklearn_models('knn')
    RF  = load_sklearn_models('rf')

    modelos = [
        ("EasyOCR", "ocr", reader),
        ("SVM", "sklearn", SVM),
        ("KNN", "sklearn", KNN),
        ("Random Forest", "sklearn", RF)
    ]

    resultados = []

    for nombre, tipo, modelo in modelos:
        print(f"➡️ Probando modelo {nombre}...")
        m_acc, s_acc, y_true_char, y_pred_char, sim = test_model(
            modelo, tipo, truth, fotos, YOLO, return_preds=True
        )
        resultados.append((nombre, tipo, m_acc, s_acc, sim))

        # === Matriz de confusión de caracteres ===
        # labels = sorted(list(set(y_true_char + y_pred_char)))
        # cm = confusion_matrix(y_true_char, y_pred_char, labels=labels)

        # fig, ax = plt.subplots(figsize=(8, 6))
        # disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        # disp.plot(cmap="Blues", ax=ax, colorbar=False)
        # ax.set_title(f"Matriz de Confusión de Caracteres - {nombre}")
        # plt.xticks(rotation=45)
        # plt.tight_layout()
        # plt.show()

        # === Matriz de confusión de caracteres (normalizada) ===
        labels = sorted(set(y_true_char + y_pred_char))
        cm = confusion_matrix(y_true_char, y_pred_char, labels=labels, normalize="true")

        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(
            cmap="Blues",
            ax=ax,
            colorbar=True,
            values_format=".2f",   # ← dos decimales sin bucle
            # include_values=True  # (por defecto) escribe los valores
        )

        ax.set_title("Matriz de confusión (normalizada)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    # === Mostrar resumen de métricas ===
    print("\n📊 RESULTADOS FINALES 📊")
    print("=" * 80)
    print(f"{'Modelo':<15} {'Tipo':<10} {'Matrículas OK':>15} {'Símbolos OK':>15} {'Levenshtein Distance':>20}")
    print("-" * 80)

    for modelo, tipo, m_acc, s_acc, sim in resultados:
        print(f"{modelo:<15} {tipo:<10} {m_acc:>15.2f} {s_acc:>15.2f} {sim:>20.2f}")
    print("=" * 80)

    # Retornar resultados si se quieren usar después
    return resultados

def adapt_df():
    # Carpeta con las imágenes
    fotos_dir = PROJECT_ROOT / "mat_españolas" 

    # Buscar solo imágenes (puedes añadir más extensiones si quieres)
    image_extensions = (".jpg", ".jpeg", ".png")

    # Crear listas con los nombres
    image_ids = []
    matriculas = []

    for img_path in fotos_dir.iterdir():
        if img_path.suffix.lower() in image_extensions:
            image_ids.append(img_path.name)           # con extensión
            matriculas.append(img_path.stem.upper())  # sin extensión, en mayúsculas por claridad

    # Crear DataFrame
    df = pd.DataFrame({
        "image_id": image_ids,
        "matricula": matriculas
    })

    # Guardar en CSV
    output_csv = PROJECT_ROOT / "matriculas.csv"
    df.to_csv(output_csv, index=False, encoding="utf-8")

    print(f"✅ CSV creado correctamente en: {output_csv}")
    print(df.head())

def move_imgs():
    # === RUTAS ===
    csv_path = PROJECT_ROOT / "matriculas filtradas.csv"              # CSV con los nombres de imágenes
    source_dir = PROJECT_ROOT / "mat_españolas"            # Carpeta original donde están las imágenes
    target_dir = PROJECT_ROOT / "fotos_buenas_esp"       # Carpeta destino

    # Crear carpeta destino si no existe
    target_dir.mkdir(parents=True, exist_ok=True)

    # === LEER CSV ===
    df = pd.read_csv(csv_path)

    # Nombre de la columna que contiene los nombres de archivo (ajústalo si es distinto)
    col_name = "photo_id"

    # === MOVER SOLO LAS IMÁGENES DEL CSV ===
    moved = 0
    missing = 0

    for filename in df[col_name]:
        src_path = source_dir / filename
        dst_path = target_dir / filename

        if src_path.exists():
            shutil.move(str(src_path), str(dst_path))
            moved += 1
        else:
            print(f"⚠️ No se encontró: {filename}")
            missing += 1

    print(f"\n✅ Imágenes movidas: {moved}")
    print(f"⚠️ No encontradas: {missing}")
    print(f"📁 Guardadas en: {target_dir}")

if __name__ == '__main__':
    # test_preocr()
    # create_df()
    # adapt_df()
    # move_imgs()
    fotos = PROJECT_ROOT / "fotos_buenas_esp"
    df = pd.read_csv(PROJECT_ROOT / "Version_3_1" / "datos_filtrados.csv")
    weights = PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt"
    yolo_model = YOLO(weights)

    test_models(df, fotos, yolo_model)
