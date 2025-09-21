# ...existing code...
from pathlib import Path
from ultralytics import YOLO
import cv2
import sys
import numpy as np

# compute project root so all paths are relative and portable
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# relative (project-root) paths
weights = str(PROJECT_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt")
img_path = str(PROJECT_ROOT / "fotos" / "PRUEBA2.jpg")
out_dir = PROJECT_ROOT / "runs" / "detect" / "from_use"

# checks
if not Path(weights).exists():
    raise FileNotFoundError(f"Weights not found: {weights}")
if not Path(img_path).exists():
    raise FileNotFoundError(f"Image not found: {img_path}")

model = YOLO(weights)
print("Model class names:", model.names)

# predict (lower conf to show small plates)
results = model.predict(source=img_path, imgsz=640, conf=0.05, iou=0.45, device="cpu", save=False)

r = results[0]
boxes = getattr(r, "boxes", None)
if boxes is None or len(boxes) == 0:
    print("No boxes detected.")
else:
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    for i, b in enumerate(xyxy):
        cname = model.names.get(cls[i], str(cls[i])) if isinstance(model.names, dict) else model.names[cls[i]]
        print(f"Box {i}: class={cname}, conf={conf[i]:.3f}, xyxy={b}")

# save annotated image (create parent dirs if needed)
out_dir.mkdir(parents=True, exist_ok=True)
out = r.plot()  # ndarray (may be RGB or BGR)
save_path = out_dir / (Path(img_path).stem + "_annotated.jpg")

# load original image with OpenCV (BGR) and resize to match plot if necessary
orig_bgr = cv2.imread(img_path)
if orig_bgr is None:
    # fallback: assume out is RGB and save via PIL
    from PIL import Image
    Image.fromarray(out).save(str(save_path))
else:
    if orig_bgr.shape[:2] != out.shape[:2]:
        orig_resized = cv2.resize(orig_bgr, (out.shape[1], out.shape[0]))
    else:
        orig_resized = orig_bgr

    # compare differences to decide if out is RGB (so convert) or BGR (no convert)
    diff_if_out_is_bgr = np.mean(np.abs(orig_resized.astype(int) - out.astype(int)))
    diff_if_out_is_rgb = np.mean(np.abs(orig_resized.astype(int) - out[..., ::-1].astype(int)))

    if diff_if_out_is_rgb < diff_if_out_is_bgr:
        # out is RGB -> convert to BGR for cv2.imwrite
        final = out[..., ::-1]
    else:
        # out already BGR
        final = out

    cv2.imwrite(str(save_path), final)

print("Saved annotated image to:", save_path)
# ...existing code...