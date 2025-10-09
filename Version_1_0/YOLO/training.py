from pathlib import Path
from ultralytics import YOLO

# ...existing code...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# prefer a local checkpoint if present, otherwise let Ultralytics download a standard small model
local_checkpoint = PROJECT_ROOT / "YOLO" / "YOLOv11.1.pt"
weights = str(local_checkpoint) if local_checkpoint.exists() else "yolov8n.pt"

# data yaml path relative to project root
data_yaml = str(PROJECT_ROOT / "dataset" / "license_plate.yaml")

# Cargar modelo base preentrenado (uses local weights if present)
model = YOLO(weights)

# Entrenar con tu dataset
model.train(
    data=data_yaml,  # Ruta a tu YAML (relative)
    epochs=100,        # número de epochs
    imgsz=640,         # tamaño de las imágenes (recomendado: 640)
    batch=16,          # ajusta según memoria disponible
    device="cpu"       # usa "0" si tienes GPU
)