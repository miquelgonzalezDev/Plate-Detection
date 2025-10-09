from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix
import itertools

from platefinder import find_plate
from segmentation import segment_license_plate
from OCR.easyocr import recognize_character
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Configuración (ajusta si es necesario)
DATASET_CSV = PROJECT_ROOT / "Version_3_1" / "datos_filtrados.csv"
IMAGES_DIR = PROJECT_ROOT / "fotos"
WEIGHTS = PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt"
OUT_PNG = PROJECT_ROOT / "Version_3_1" / "reports" / "confusion_matrix_rf.png"

# Character set: 10 digits + 21 allowed letters (Spanish plates exclude vowels and Q)
CLASSES = list("0123456789BCDFGHJKLMNPRSTVWXYZ")
IDX = {c: i for i, c in enumerate(CLASSES)}

def load_sklearn_model(mode: str, model_path: str | None) -> object | None:
    if mode not in ("svm", "knn", "rf"):
        return None
    if model_path:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        return joblib.load(model_path)
    # Default to project models folder
    models_dir = PROJECT_ROOT / "Version_3_1" / "models" / "modelos_entrenados"
    names = {"svm": "svm_model.pkl", "knn": "knn_model.pkl", "rf": "rf_model.pkl"}
    path = models_dir / names[mode]
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)

def recognize_with_sklearn(segment: np.ndarray, model) -> tuple[str, float]:
    try:
        if len(segment.shape) == 3:
            segment = cv2.cvtColor(segment, cv2.COLOR_BGR2GRAY)
        vec = (segment.flatten() / 255.0).reshape(1, -1)
        pred = model.predict(vec)[0]
        conf = 0.0
        if hasattr(model, "predict_proba"):
            conf = float(np.max(model.predict_proba(vec)[0]))
        elif hasattr(model, "decision_function"):
            decision = model.decision_function(vec)[0]
            conf = float(np.max(decision)) if isinstance(decision, np.ndarray) else abs(float(decision))
        else:
            conf = 1.0
        return str(pred), conf
    except Exception:
        return "", 0.0

def predict_plate_text(image_path: str, yolo_model: YOLO, mode: str, skl_model=None) -> str:
    res = find_plate(image_path, yolo_model)
    if res is None:
        return ""
    # find_plate returns (bbox, conf)
    bbox, _ = res
    image = cv2.imread(image_path)
    if image is None:
        return ""
    segments, _, _ = segment_license_plate(image, bbox, (100, 50))
    text = []
    for i, seg in enumerate(segments):
        if mode == "ocr":
            ch, _ = recognize_character(seg, char_position=i)
        else:
            ch, _ = recognize_with_sklearn(seg, skl_model)
        ch = (ch or "").strip().upper()
        if len(ch) > 1:
            ch = ch[0]
        text.append(ch if ch in IDX else "?")
    return "".join(text)

def pairs_from_texts(true_text: str, pred_text: str) -> list[tuple[str, str]]:
    n = min(len(true_text), len(pred_text))
    pairs = []
    for i in range(n):
        t = true_text[i].upper()
        p = pred_text[i].upper()
        if t in IDX and p in IDX:
            pairs.append((t, p))
    return pairs

def draw_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path, normalize: bool = True):
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
    except Exception:
        print("Matplotlib no disponible; no se guarda la imagen.")
        return
    cm_plot = cm.astype("float")
    if normalize:
        row_sums = cm_plot.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_plot = cm_plot / row_sums

    plt.figure(figsize=(12, 10))
    plt.imshow(cm_plot, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Matriz de confusión (carácter)")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=90)
    plt.yticks(tick_marks, labels)

    fmt = ".2f" if normalize else "d"
    thresh = cm_plot.max() / 2.0 if cm_plot.size else 0.5
    for i, j in itertools.product(range(cm_plot.shape[0]), range(cm_plot.shape[1])):
        val = cm_plot[i, j]
        if not np.isfinite(val):
            continue
        plt.text(j, i, format(val, fmt),
                 horizontalalignment="center",
                 color="white" if val > thresh else "black",
                 fontsize=7)

    plt.ylabel("Etiqueta real")
    plt.xlabel("Etiqueta predicha")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Guardada matriz de confusión en: {out_path}")

def elegir_modo() -> str:
    print("\n" + "=" * 60)
    print("SELECCIONAR MODO DE RECONOCIMIENTO")
    print("=" * 60)
    print("1. OCR (EasyOCR)")
    print("2. SVM")
    print("3. KNN")
    print("4. Random Forest")
    print("=" * 60)
    choice = input("Seleccione una opción (1-4): ").strip()
    mapa = {"1": "ocr", "2": "svm", "3": "knn", "4": "rf"}
    return mapa.get(choice, "ocr")

def main():
    # Validaciones básicas
    if not DATASET_CSV.exists():
        raise FileNotFoundError(f"CSV no encontrado: {DATASET_CSV}")
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Carpeta de imágenes no encontrada: {IMAGES_DIR}")
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Pesos YOLO no encontrados: {WEIGHTS}")

    df = pd.read_csv(DATASET_CSV)
    if not {"photo_id", "license_plate"}.issubset(df.columns):
        raise ValueError("El CSV debe contener: photo_id, license_plate")

    mode = elegir_modo()
    print(f"\nModo seleccionado: {mode.upper()}")

    yolo = YOLO(str(WEIGHTS))
    skl_model = load_sklearn_model(mode, None) if mode != "ocr" else None

    y_true_chars = []
    y_pred_chars = []
    total = 0
    exact_matches = 0

    for _, row in df.iterrows():
        photo_id = str(row["photo_id"])
        true_plate = str(row["license_plate"]).strip().upper()

        img_path = IMAGES_DIR / photo_id
        if not img_path.exists():
            found = list(IMAGES_DIR.rglob(photo_id))
            img_path = found[0] if found else None
        if img_path is None or not img_path.exists():
            print(f"Falta imagen: {photo_id}")
            continue

        pred_plate = predict_plate_text(str(img_path), yolo, mode, skl_model)
        pairs = pairs_from_texts(true_plate, pred_plate)
        if pairs:
            t_chars, p_chars = zip(*pairs)
            y_true_chars.extend([IDX[c] for c in t_chars])
            y_pred_chars.extend([IDX[c] for c in p_chars])

        total += 1
        if pred_plate == true_plate:
            exact_matches += 1

        print(f"{photo_id}: GT={true_plate} | PRED={pred_plate}")

    if not y_true_chars:
        print("Sin pares de caracteres para evaluar. Revisa rutas/detecciones.")
        return

    cm = confusion_matrix(y_true_chars, y_pred_chars, labels=list(range(len(CLASSES))))
    char_acc = (np.array(y_true_chars) == np.array(y_pred_chars)).mean()
    plate_acc = exact_matches / total if total else 0.0

    print("\nResumen")
    print(f"- Muestras evaluadas: {total}")
    print(f"- Accuracy por carácter: {char_acc:.2%}")
    print(f"- Exact match por matrícula: {plate_acc:.2%}")

    draw_confusion_matrix(cm, CLASSES, OUT_PNG, normalize=True)

if __name__ == "__main__":
    main()