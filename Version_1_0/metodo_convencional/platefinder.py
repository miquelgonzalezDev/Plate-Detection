# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
import os
import cv2
from ..binary_image import binarise, cleaner

# Funciones con filtros geometricos basicos que encuentran las matriculas
def encontrar_matricula(img):
    # Buscar contornos
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    mejor_rect = None
    mejor_area = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / float(h) if h > 0 else 0

        # Filtros típicos para una matrícula (ajusta según tus imágenes)
        if 2 < aspect_ratio < 6 and area > mejor_area:
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)

            if len(approx) == 4:
                mejor_area = area
                mejor_rect = (x, y, w, h)

    # Dibujar el rectángulo encontrado
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if mejor_rect:
        x, y, w, h = mejor_rect
        cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Mostrar resultados
    print(mejor_area)
    cv2.namedWindow("Posible matricula", cv2.WINDOW_NORMAL)
    cv2.imshow("Posible matricula", img_color)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return mejor_rect

def encontrar_matriculas():
    """Función de prueba para encontar_matriculas en todas las imágenes del directorio 'fotos'."""
    # Directorio que contiene las imágenes
    image_dir = 'fotos'
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

    try:
        files = os.listdir(image_dir)
    except FileNotFoundError:
        print(f"Error: No se encontró el directorio '{image_dir}'")

    # Filtrar solo archivos de imagen
    image_files = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]

    if not image_files:
        print(f"No se encontraron imágenes en el directorio '{image_dir}'")

    # Procesar cada imagen
    for img_file in image_files:
        image_path = os.path.join(image_dir, img_file)
        image = cv2.imread(image_path)

        # Binarizar la imagen
        binary_image = binarise(image)

        # # Prueba de mejora de contornos con morfología
        # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        # image = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)

        # # Prueba de mejora de contornos con función hecha a mano (resultados lentos)
        image = cleaner(binary_image, 21)

        # Llamar a la función de encontrar matrículas
        rect = encontrar_matricula(image)
        print(rect)


if __name__ == '__main__':
    # test_binarize()
    encontrar_matriculas()