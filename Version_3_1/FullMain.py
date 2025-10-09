"""
Created by: Miquel Gonzalez
Created on: 07/10/2025
"""
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
from platefinder import find_plate
from segmentation import segment_license_plate, visualize_segmentation, create_segments_display
from OCR.easyocr import recognize_character
import easyocr

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def process_single_image(image_path, model, output_dir, reader):
    """Procesa una imagen y guarda los resultados visuales."""
    print(f"\n{'=' * 60}")
    print(f"Procesando: {Path(image_path).name}")
    print(f"{'=' * 60}")

    # Detectar matrícula
    bbox, confianza = find_plate(image_path, model)
    print(f"Matrícula encontrada - Confianza: {confianza:.2%}")

    # Cargar imagen
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: No se pudo cargar la imagen {image_path}")
        return None

    # Segmentar caracteres
    segments, binary_plate, segment_coords = segment_license_plate(image, bbox, (50, 100))
    print(f"Caracteres detectados: {len(segments)}")

    # Reconocer cada carácter
    plate_text = ""
    char_confidences = []

    for i, segment in enumerate(segments):
        char, conf = recognize_character(reader, segment, char_position=i)
        if char:
            plate_text += char
            char_confidences.append(conf)
            print(f"  Carácter {i + 1}: '{char}' (confianza: {conf:.2%})")
        else:
            plate_text += "?"
            char_confidences.append(0.0)
            print(f"  Carácter {i + 1}: NO RECONOCIDO")

    avg_confidence = np.mean(char_confidences) if char_confidences else 0.0
    print(f"\n✓ Texto final: {plate_text} (confianza media: {avg_confidence:.2%})")

    # Crear imagen de resultado combinada
    result_image = visualize_segmentation(image, bbox, segments, binary_plate, segment_coords)

    # Añadir texto reconocido a la imagen
    result_with_text = result_image.copy()
    text_y = result_with_text.shape[0] - 20
    cv2.putText(result_with_text, f"Matricula: {plate_text}",
                (10, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(result_with_text, f"Conf: {avg_confidence:.1%}",
                (10, text_y + 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2, cv2.LINE_AA)

    # main# Preparar nombre base para archivos
    base_name = Path(image_path).stem

    # #_output = output_dir / f"{base_name}_resultado.jpg"
    # cv2.imwrite(str(main_output), result_with_text)

    # # Guardar placa binarizada
    # binary_output = output_dir / f"{base_name}_binarizada.jpg"
    # cv2.imwrite(str(binary_output), binary_plate)

    # Guardar segmentos individuales
    if segments:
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

    print(f"✓ Resultados guardados en: {output_dir}")

    return plate_text, avg_confidence


def main():
    """Procesa todas las imágenes en la carpeta fotos."""
    # Rutas
    fotos_dir = PROJECT_ROOT / "fotos"
    output_dir = PROJECT_ROOT / "resultadosv31"
    weights = PROJECT_ROOT / "Version_3_1" / "YOLO" / "best.pt"

    reader = easyocr.Reader(['es', 'en'], gpu=False, verbose=False)

    # Validar rutas
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not fotos_dir.exists():
        raise FileNotFoundError(f"Directorio de fotos no encontrado: {fotos_dir}")

    # Crear directorio de salida
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"Directorio de salida: {output_dir}")

    # Cargar modelo
    print(f"Cargando modelo YOLO desde: {weights}")
    model = YOLO(str(weights))

    # Obtener todas las imágenes
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [f for f in fotos_dir.iterdir()
                   if f.suffix.lower() in image_extensions]

    if not image_files:
        print(f"No se encontraron imágenes en {fotos_dir}")
        return

    print(f"\nSe procesarán {len(image_files)} imágenes")

    # Procesar cada imagen
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}]")
        try:
            plate_text, confidence = process_single_image(str(image_path), model, output_dir, reader)
            results.append({
                'imagen': image_path.name,
                'matricula': plate_text,
                'confianza': confidence
            })
        except Exception as e:
            print(f"✗ Error procesando {image_path.name}: {str(e)}")
            results.append({
                'imagen': image_path.name,
                'matricula': 'ERROR',
                'confianza': 0.0
            })

    # Guardar resumen en archivo de texto
    summary_file = output_dir / "resumen_resultados.txt"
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


if __name__ == '__main__':
    main()