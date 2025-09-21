import os
import xml.etree.ElementTree as ET
from pathlib import Path

# ROOT now computed relative to project root so script works on other PCs
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT = PROJECT_ROOT / "dataset"

# change classes if you have more than one
CLASSES = ["license_plate"]

def convert_xml(xml_path, out_txt_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        return
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    out_lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in CLASSES:
            # skip unknown classes or add mapping as needed
            continue
        cls_id = CLASSES.index(name)
        b = obj.find("bndbox")
        xmin = float(b.find("xmin").text)
        ymin = float(b.find("ymin").text)
        xmax = float(b.find("xmax").text)
        ymax = float(b.find("ymax").text)
        # convert to YOLO format (x_center y_center width height) normalized
        x_center = ((xmin + xmax) / 2.0) / w
        y_center = ((ymin + ymax) / 2.0) / h
        box_w = (xmax - xmin) / w
        box_h = (ymax - ymin) / h
        out_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
    if out_lines:
        os.makedirs(os.path.dirname(out_txt_path), exist_ok=True)
        with open(out_txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines))

def convert_dir(xml_dir, txt_dir):
    for fname in os.listdir(xml_dir):
        if not fname.lower().endswith(".xml"):
            continue
        xml_path = os.path.join(xml_dir, fname)
        base = os.path.splitext(fname)[0]
        txt_path = os.path.join(txt_dir, base + ".txt")
        convert_xml(xml_path, txt_path)

if __name__ == "__main__":
    # convert train and val (paths are relative to project root)
    convert_dir(os.path.join(str(ROOT), "labels", "train"), os.path.join(str(ROOT), "labels", "train"))
    convert_dir(os.path.join(str(ROOT), "labels", "val"), os.path.join(str(ROOT), "labels", "val"))
    print("Conversion done.")