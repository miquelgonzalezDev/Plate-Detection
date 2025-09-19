# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
from image_filters import gray_scale, gaussian_blur, otsu_threshold, threshold_binary, invert_colors, hsv_filter, cleaner, encontrar_matricula
import cv2
import numpy as np


def binarise(original_image):
    """
    Binariza una imagen aplicando filtros HSV, desenfoque gaussiano,
    umbralización OTSU e inversión de colores.
    """
    # Convertir a HSV y extraer el canal de valor (V)
    hsv_image = hsv_filter(original_image)
    hsv_channel = hsv_image[:, :, 2]  # Canal V (brillo)

    # Aplicar desenfoque gaussiano
    blurred_image = gaussian_blur(hsv_channel, (5, 5))

    # Aplicar umbralización OTSU
    threshold_image = otsu_threshold(blurred_image)

    # Invertir colores
    result_image = invert_colors(threshold_image)

    # seguramente debamos crear un filtro morfologico para limpiar la imagen o rellenar los blancos o algo asi
    #result_image =

    return result_image


import os

def test_binarize():
    """Función de prueba para binarise en todas las imágenes del directorio 'fotos'."""
    # Directorio que contiene las imágenes
    image_dir = 'fotos'
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

    try:
        files = os.listdir(image_dir)
    except FileNotFoundError:
        print(f"Error: No se encontró el directorio '{image_dir}'")
        return

    # Filtrar solo archivos de imagen
    image_files = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]

    if not image_files:
        print(f"No se encontraron imágenes en el directorio '{image_dir}'")
        return

    # Procesar cada imagen
    for img_file in image_files:
        image_path = os.path.join(image_dir, img_file)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Error: No se pudo cargar la imagen {image_path}")
            continue

        print(f"Procesando: {img_file}")

        # Binarizar la imagen
        binary_image = binarise(image)

        # Asegurarse de que ambas imágenes tengan el mismo número de canales para concatenarlas
        if len(image.shape) == 3 and len(binary_image.shape) == 2:
            # Convertir la imagen binaria a 3 canales
            binary_display = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
        else:
            binary_display = binary_image

        # Redimensionar si las imágenes son de diferentes tamaños
        if image.shape[:2] != binary_display.shape[:2]:
            binary_display = cv2.resize(binary_display, (image.shape[1], image.shape[0]))

        # Combinar imágenes horizontalmente
        combined_image = np.hstack((image, binary_display))

        # Crear ventana y configurarla para mostrar a tamaño normal
        window_name = f'Original y Binaria - {img_file}'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, combined_image)

        # Ajustar el tamaño de la ventana para ver la imagen completa
        cv2.resizeWindow(window_name, combined_image.shape[1] // 2, combined_image.shape[0] // 2)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def test_encontrar_matriculas():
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
    test_encontrar_matriculas()
