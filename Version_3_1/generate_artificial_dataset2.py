import cv2
import numpy as np
from pathlib import Path
import random

# Configuración
PROJECT_ROOT = Path(__file__).parent.parent.parent
CHARACTERS_DIR = PROJECT_ROOT / "Version_3_1" / "models" / "CharactersPlate"
OUTPUT_DIR = PROJECT_ROOT / "Version_3_1" / "models" / "artificial_dataset"

# Distribución por número de transformaciones (total: 400 imágenes)
TRANSFORMATION_DISTRIBUTION = {
    0: 80,  # 20%: Sin transformaciones
    1: 120,  # 30%: 1 transformación
    2: 100,  # 25%: 2 transformaciones
    3: 60,  # 15%: 3 transformaciones
    4: 40  # 10%: 4+ transformaciones
}

TOTAL_IMAGES = sum(TRANSFORMATION_DISTRIBUTION.values())


def apply_single_transformation(img: np.ndarray, transform_type: str, intensity_level: str) -> np.ndarray:
    """
    Aplica una única transformación a la imagen.

    Args:
        img: Imagen a transformar
        transform_type: Tipo de transformación ('rotation', 'scale', 'shift', 'noise', 'morph', 'brightness', 'blur')
        intensity_level: 'low', 'medium' o 'high' para controlar la intensidad
    """
    result = img.copy()
    h, w = result.shape[:2]

    # Definir rangos según nivel de intensidad (optimizados para matrículas)
    if intensity_level == 'low':
        rotation_range = (-1, 1)  # Rotación muy sutil
        scale_range = (0.98, 1.02)  # Escalado mínimo
        shift_range = (-1, 1)  # Desplazamiento de 1 píxel
        noise_range = (1, 3)  # Ruido muy bajo
        brightness_range = (0.95, 1.05)  # Brillo casi neutro
        morph_iterations = 1
        blur_kernel = 3

    elif intensity_level == 'medium':
        rotation_range = (-2, 2)  # Rotación ligera
        scale_range = (0.95, 1.05)  # Escalado ligero
        shift_range = (-2, 2)  # Desplazamiento de 2 píxeles
        noise_range = (3, 8)  # Ruido moderado
        brightness_range = (0.85, 1.15)  # Variación de brillo moderada
        morph_iterations = 1
        blur_kernel = 3

    else:  # 'high'
        rotation_range = (-3, 3)  # Rotación más notoria (pero controlada)
        scale_range = (0.92, 1.08)  # Escalado más pronunciado
        shift_range = (-3, 3)  # Desplazamiento de 3 píxeles
        noise_range = (5, 15)  # Ruido considerable
        brightness_range = (0.75, 1.25)  # Variación de brillo notable
        morph_iterations = 1
        blur_kernel = 5

    if transform_type == 'rotation':
        angle = random.uniform(*rotation_range)
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        result = cv2.warpAffine(result, matrix, (w, h), borderValue=0)

    elif transform_type == 'scale':
        scale = random.uniform(*scale_range)
        new_w, new_h = int(w * scale), int(h * scale)
        result = cv2.resize(result, (new_w, new_h))

        if scale > 1.0:
            start_x = (new_w - w) // 2
            start_y = (new_h - h) // 2
            result = result[start_y:start_y + h, start_x:start_x + w]
        else:
            pad_x = (w - new_w) // 2
            pad_y = (h - new_h) // 2
            result = cv2.copyMakeBorder(result, pad_y, h - new_h - pad_y,
                                        pad_x, w - new_w - pad_x,
                                        cv2.BORDER_CONSTANT, value=0)

    elif transform_type == 'shift':
        shift_x = random.randint(*shift_range)
        shift_y = random.randint(*shift_range)
        matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        result = cv2.warpAffine(result, matrix, (w, h), borderValue=0)

    elif transform_type == 'noise':
        noise_std = random.uniform(*noise_range)
        noise = np.random.normal(0, noise_std, result.shape)
        result = np.clip(result + noise, 0, 255).astype(np.uint8)

    elif transform_type == 'morph':
        kernel_size = random.choice([2, 3])
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        if random.choice([True, False]):
            result = cv2.erode(result, kernel, iterations=morph_iterations)
        else:
            result = cv2.dilate(result, kernel, iterations=morph_iterations)

    elif transform_type == 'brightness':
        brightness = random.uniform(*brightness_range)
        result = np.clip(result * brightness, 0, 255).astype(np.uint8)

    elif transform_type == 'blur':
        result = cv2.GaussianBlur(result, (blur_kernel, blur_kernel), 0)

    return result


def apply_n_transformations(image: np.ndarray, n_transforms: int) -> np.ndarray:
    """
    Aplica exactamente n transformaciones aleatorias a la imagen.

    Args:
        image: Imagen original
        n_transforms: Número de transformaciones a aplicar (0-7)
    """
    if n_transforms == 0:
        return image.copy()

    img = image.copy()

    # Tipos de transformaciones disponibles
    available_transforms = ['rotation', 'scale', 'shift', 'noise',
                            'morph', 'brightness', 'blur']

    # Seleccionar n transformaciones aleatorias sin repetición
    selected_transforms = random.sample(available_transforms,
                                        min(n_transforms, len(available_transforms)))

    # Si se piden más transformaciones que las disponibles, permitir repetición
    if n_transforms > len(available_transforms):
        extra_transforms = random.choices(available_transforms,
                                          k=n_transforms - len(available_transforms))
        selected_transforms.extend(extra_transforms)

    # Aplicar cada transformación con nivel de intensidad aleatorio (low/medium/high)
    for transform in selected_transforms:
        intensity_level = random.choice(['low', 'medium', 'high'])
        img = apply_single_transformation(img, transform, intensity_level)

    # Re-binarizar al final
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    return img


def generate_distributed_dataset():
    """
    Genera dataset con distribución específica de número de transformaciones.
    """
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    character_files = [f for f in CHARACTERS_DIR.iterdir()
                       if f.suffix.lower() in image_extensions]

    if not character_files:
        print(f"No se encontraron imágenes en {CHARACTERS_DIR}")
        return

    print(f"\n{'=' * 70}")
    print("GENERADOR DE DATASET PARA SEGMENTOS DE MATRÍCULAS")
    print(f"{'=' * 70}")
    print(f"Caracteres originales: {len(character_files)}")
    print(f"\nDistribución por carácter ({TOTAL_IMAGES} imágenes):")

    for n_transforms, count in sorted(TRANSFORMATION_DISTRIBUTION.items()):
        percentage = (count / TOTAL_IMAGES) * 100
        if n_transforms == 0:
            print(f"  • {count:3d} ({percentage:5.1f}%) - Sin transformaciones")
        else:
            print(f"  • {count:3d} ({percentage:5.1f}%) - {n_transforms} transformación(es)")

    print(f"\nCada transformación usa intensidad LOW, MEDIUM o HIGH aleatoriamente")
    print(f"Optimizado para segmentos de matrículas (ángulo frontal)")
    print(f"{'=' * 70}\n")

    total_generated = 0
    stats = {n: 0 for n in TRANSFORMATION_DISTRIBUTION.keys()}

    for char_file in character_files:
        img = cv2.imread(str(char_file), cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Error al leer {char_file.name}")
            continue

        char_name = char_file.stem
        char_output_dir = OUTPUT_DIR / char_name
        char_output_dir.mkdir(exist_ok=True, parents=True)

        # Guardar imagen original
        cv2.imwrite(str(char_output_dir / f"{char_name}_original.png"), img)

        variation_counter = 0

        # Generar variaciones según distribución
        for n_transforms, count in TRANSFORMATION_DISTRIBUTION.items():
            for i in range(count):
                augmented = apply_n_transformations(img, n_transforms)
                output_path = char_output_dir / f"{char_name}_{variation_counter:03d}.png"
                cv2.imwrite(str(output_path), augmented)
                total_generated += 1
                variation_counter += 1
                stats[n_transforms] += 1

        print(f"✓ {char_name}: {variation_counter} imágenes generadas")

    print(f"\n{'=' * 70}")
    print("✓ DATASET GENERADO EXITOSAMENTE")
    print(f"{'=' * 70}")
    print(f"Total de imágenes: {total_generated}")
    print(f"\nDesglose por transformaciones:")
    for n_transforms in sorted(stats.keys()):
        count = stats[n_transforms]
        percentage = (count / total_generated) * 100
        if n_transforms == 0:
            print(f"  • Sin transformaciones: {count} ({percentage:.1f}%)")
        else:
            print(f"  • {n_transforms} transformación(es): {count} ({percentage:.1f}%)")
    print(f"\nDirectorio: {OUTPUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    generate_distributed_dataset()
    print("\n✅ Proceso completado")