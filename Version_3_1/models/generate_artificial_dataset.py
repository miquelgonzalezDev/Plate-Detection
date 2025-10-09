import cv2
import numpy as np
from pathlib import Path
import random
from typing import Tuple

# Configuración
PROJECT_ROOT = Path(__file__).parent.parent.parent
CHARACTERS_DIR = PROJECT_ROOT / "Version_3_1" / "models" / "CharactersPlate"
OUTPUT_DIR = PROJECT_ROOT / "Version_3_1" / "models" / "artificial_dataset"
NUM_VARIATIONS = 300


def apply_augmentations(image: np.ndarray) -> np.ndarray:
    """Aplica augmentaciones aleatorias a la imagen."""
    img = image.copy()

    # 1. Rotación aleatoria (-15 a +15 grados)
    angle = random.uniform(-10, 10)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    img = cv2.warpAffine(img, matrix, (w, h), borderValue=0)

    # 2. Escalado aleatorio (0.8 a 1.2)
    scale = random.uniform(0.9, 1.1)
    new_w, new_h = int(w * scale), int(h * scale)
    img = cv2.resize(img, (new_w, new_h))
    # Recortar o añadir padding para mantener tamaño original
    if scale > 1.0:
        start_x = (new_w - w) // 2
        start_y = (new_h - h) // 2
        img = img[start_y:start_y + h, start_x:start_x + w]
    else:
        pad_x = (w - new_w) // 2
        pad_y = (h - new_h) // 2
        img = cv2.copyMakeBorder(img, pad_y, h - new_h - pad_y, pad_x, w - new_w - pad_x,
                                 cv2.BORDER_CONSTANT, value=0)

    # 3. Desplazamiento aleatorio
    shift_x = random.randint(-1, 1)
    shift_y = random.randint(-1, 1)
    matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    img = cv2.warpAffine(img, matrix, (w, h), borderValue=0)

    # 4. Añadir ruido gaussiano
    noise = np.random.normal(0, random.uniform(5, 20), img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)

    # 5. Erosión/Dilatación aleatoria
    if random.choice([True, False]):
        kernel_size = random.choice([2, 3])
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        if random.choice([True, False]):
            img = cv2.erode(img, kernel, iterations=1)
        else:
            img = cv2.dilate(img, kernel, iterations=1)

    # 6. Ajuste de brillo
    brightness = random.uniform(0.7, 1.3)
    img = np.clip(img * brightness, 0, 255).astype(np.uint8)

    # 7. Desenfoque aleatorio
    if random.random() < 0.3:
        blur_size = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (blur_size, blur_size), 0)

    # 8. Re-binarizar para mantener contraste
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    return img


def generate_augmented_dataset():
    """Genera el dataset artificial con variaciones."""
    # Crear directorio de salida
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # Obtener todas las imágenes de caracteres
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    character_files = [f for f in CHARACTERS_DIR.iterdir()
                       if f.suffix.lower() in image_extensions]

    if not character_files:
        print(f"No se encontraron imágenes en {CHARACTERS_DIR}")
        return

    print(f"Caracteres originales encontrados: {len(character_files)}")
    print(f"Generando {NUM_VARIATIONS} variaciones por carácter...")

    total_generated = 0

    for char_file in character_files:
        # Leer imagen original
        img = cv2.imread(str(char_file), cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Error al leer {char_file.name}")
            continue

        # Obtener nombre del carácter (sin extensión)
        char_name = char_file.stem

        # Crear subdirectorio para este carácter
        char_output_dir = OUTPUT_DIR / char_name
        char_output_dir.mkdir(exist_ok=True, parents=True)

        # Guardar imagen original
        cv2.imwrite(str(char_output_dir / f"{char_name}_original.png"), img)

        # Generar variaciones
        for i in range(NUM_VARIATIONS):
            augmented = apply_augmentations(img)
            output_path = char_output_dir / f"{char_name}_var_{i:03d}.png"
            cv2.imwrite(str(output_path), augmented)
            total_generated += 1

        print(f"✓ {char_name}: {NUM_VARIATIONS} variaciones generadas")

    print(f"\n{'=' * 60}")
    print(f"✓ DATASET GENERADO EXITOSAMENTE")
    print(f"Total de imágenes generadas: {total_generated}")
    print(f"Directorio de salida: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    generate_augmented_dataset()