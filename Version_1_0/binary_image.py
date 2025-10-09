# -*- coding: utf-8 -*-
"""
Created on 15/09/2025
By: Miquel Gonzalez
"""
from Version_1_0.image_filters import gray_scale, gaussian_blur, otsu_threshold, threshold_binary, invert_colors, hsv_filter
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


# Funciones con el objetivo de eliminar ruido y contornos muy grandes, no eliminan las letras
"""
El último cambio efectuado ha sido pasar de cambiar solo el pixel i a toda la cadena, 
hay que testear performance en cuanto a resultados porque creo que no es buena. Por lo
poco que he mirado, cambiar toda la cadena en una de las dos funciones es mejor que en 
ninguna, pero hacerlo en las dos es peor. A lo mejor se puede hacer en las dos pero 
bajando la 'width'. Si alguien testea godete jeje.
"""
def cleaner(image, width = 21):
    """
    Mejora los contrnos de una imagen binaria eliminando cadenas blancas sucesivas
    que exceden la anchura especificada en el parámetro 'width'.
    """
    # Llamamos a las funciones de limpieza por separado
    final = clean_rows(image, width)
    transformer = clean_columns(image, width)

    # Unimos los resultados con quedandonos con todos los pixeles blancos de ambas imagenes
    final = cv2.bitwise_or(final, transformer)
    return final
def clean_rows(image, width = 21):
    """
    Explora la imagen por filas, eliminando cadenas de pixeles blancos de más
    de 'width' de largo.
    """
    # Seteamos una copia de la imagen original y los valores que usaremos durante toda la función
    result = image.copy()
    lenght = len(image[0])
    start = int(width/2)
    finish = lenght - start - 1

    # Creamos un bucle que explora la imagen fila a fila comprobando si hay cadenas de pixeles
    for row in range(len(image)):
        for i in range(start, finish):
            if image[row][i] == 255:
                first = i - start
                last = i + start
                correct = True
                for j in range(first, last):
                    if image[row][j] != 255: # Si un pixel de la cadena es negro no cambiamos la cadena
                        correct = False
                        break
                if correct: # Si ningun pixel era negro, se cambia la cadena
                    # result[row][i] = 0
                    for j in range(first, last):
                        result[row][j] = 0
    return result
def clean_columns(image, width = 21):
    """
    Explora la imagen por columnas, eliminando cadenas de pixeles blancos de más
    de 'width' de largo.
    """
    # Seteamos una copia de la imagen original y los valores que usaremos durante toda la función
    result = image.copy()
    lenght = len(image)
    start = int(width/2)
    finish = lenght - start - 1

    # Creamos un bucle que explora la imagen columna a columna comprobando si hay cadenas de pixeles
    for column in range(len(image[0])):
        for i in range(start, finish):
            if image[i][column] == 255:
                first = i - start
                last = i + start
                correct = True
                for j in range(first, last):
                    if image[j][column] != 255: # Si un pixel de la cadena es negro no cambiamos la cadena
                        correct = False
                        break
                if correct: # Si ningun pixel era negro, se cambia la cadena
                    # result[i][column] = 0
                    for j in range(first, last):
                        result[j][column] = 0
    return result
