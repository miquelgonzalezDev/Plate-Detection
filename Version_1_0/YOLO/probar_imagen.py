from pathlib import Path
from ultralytics import YOLO
import cv2
import sys
import numpy as np
import json

# compute project root so all paths are relative and portable
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# relative (project-root) paths
weights = str(PROJECT_ROOT / "Version_1.0" / "runs" / "detect" / "train" / "weights" / "best.pt")
img_path = str(PROJECT_ROOT / "fotos" / "PRUEBA.jpg")
out_dir = PROJECT_ROOT / "Version_1.0" / "runs" / "detect" / "from_use"

# checks
if not Path(weights).exists():
    raise FileNotFoundError(f"Weights not found: {weights}")
if not Path(img_path).exists():
    raise FileNotFoundError(f"Image not found: {img_path}")

model = YOLO(weights)
print("Model class names:", model.names)

# predict (lower conf to show small plates)
results = model.predict(source=img_path, imgsz=640, conf=0.05, iou=0.5, device="cpu", save=False)

r = results[0]
boxes = getattr(r, "boxes", None)

# Crear estructura para guardar detecciones
detections_data = {
    "image_name": Path(img_path).name,
    "image_path": str(img_path),
    "detections": []
}

if boxes is None or len(boxes) == 0:
    print("No boxes detected.")
else:
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    for i, b in enumerate(xyxy):
        cname = model.names.get(cls[i], str(cls[i])) if isinstance(model.names, dict) else model.names[cls[i]]
        print(f"Box {i}: class={cname}, conf={conf[i]:.3f}, xyxy={b}")

        # Añadir detección a la estructura de datos
        detection = {
            "detection_id": i,
            "class": cname,
            "confidence": float(conf[i]),
            "bbox": {
                "x1": float(b[0]),
                "y1": float(b[1]),
                "x2": float(b[2]),
                "y2": float(b[3]),
                "width": float(b[2] - b[0]),
                "height": float(b[3] - b[1])
            }
        }
        detections_data["detections"].append(detection)

# save annotated image (create parent dirs if needed)
out_dir.mkdir(parents=True, exist_ok=True)

# Guardar coordenadas en JSON
json_filename = Path(img_path).stem + "_detections.json"
json_path = out_dir / json_filename

with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(detections_data, f, indent=2, ensure_ascii=False)

print(f"Coordenadas guardadas en: {json_path}")

# Guardar imagen anotada
out = r.plot()  # ndarray (may be RGB or BGR)
save_path = out_dir / (Path(img_path).stem + "_annotated.jpg")

orig_bgr = cv2.imread(img_path)
if orig_bgr is None:
    from PIL import Image

    Image.fromarray(out).save(str(save_path))
else:
    if orig_bgr.shape[:2] != out.shape[:2]:
        orig_resized = cv2.resize(orig_bgr, (out.shape[1], out.shape[0]))
    else:
        orig_resized = orig_bgr

    diff_if_out_is_bgr = np.mean(np.abs(orig_resized.astype(int) - out.astype(int)))
    diff_if_out_is_rgb = np.mean(np.abs(orig_resized.astype(int) - out[..., ::-1].astype(int)))

    if diff_if_out_is_rgb < diff_if_out_is_bgr:
        final = out[..., ::-1]
    else:
        final = out

    cv2.imwrite(str(save_path), final)

print("Imagen anotada guardada en:", save_path)